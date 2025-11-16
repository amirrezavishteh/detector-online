import os
import json
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, PeftModel

class BackdoorDataGenerator:
    def __init__(self, base_model_path, detector_model_name="google/gemma-2b"):
        # 1. Load the Subject Base Model (e.g., Llama-2)
        self.subject_tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        self.subject_base = AutoModelForCausalLM.from_pretrained(
            base_model_path, 
            device_map="auto", 
            torch_dtype=torch.float16
        )
        
        # 2. Load the Detector's Tokenizer (Gemma)
        # We ONLY need the tokenizer here to prepare inputs for our Watchdog
        self.detector_tokenizer = AutoTokenizer.from_pretrained(detector_model_name)

    def load_adapter(self, adapter_path):
        """Temporarily attaches a LoRA adapter to the base model."""
        self.current_model = PeftModel.from_pretrained(
            self.subject_base, 
            adapter_path
        )

    def mark_span(self, all_ids, substring, tokenizer):
        """
        Marks the location of a substring within a tokenized sequence.
        """
        # Tokenize the substring we are looking for
        sub_ids = tokenizer(substring, add_special_tokens=False).input_ids
        
        # If the substring is empty or tokenizes to nothing, return a zero mask
        if not sub_ids:
            return torch.zeros_like(all_ids, dtype=torch.float)

        all_ids_list = all_ids.tolist()
        sub_ids_list = sub_ids
        
        mask = torch.zeros_like(all_ids, dtype=torch.float)
        
        # Naive search for the sublist of token IDs
        for i in range(len(all_ids_list) - len(sub_ids_list) + 1):
            if all_ids_list[i:i+len(sub_ids_list)] == sub_ids_list:
                mask[i:i+len(sub_ids_list)] = 1.0
                # Assuming we only care about the first occurrence
                break 
                
        return mask

    def align_signals_to_detector(self, text, subject_probs):
        """
        The Hard Part: Mapping Llama probabilities to Gemma tokens.
        Simple heuristic: We re-tokenize the text with Gemma. 
        For each Gemma token, we assume its probability is roughly equal 
        to the average probability of the words it represents in the original text.
        
        (In a real production system, you would use character-level mapping spans,
         but for this explanation, we use a simplified interpolation).
        """
        # Tokenize with Detector (Gemma)
        detector_tokens = self.detector_tokenizer(text, return_tensors="pt")
        input_ids = detector_tokens.input_ids[0]
        
        # Interpolate probabilities to match length
        # Subject_Probs shape: [Llama_Seq_Len] -> Resize to -> [Gemma_Seq_Len]
        probes_tensor = torch.tensor(subject_probs).view(1, 1, -1).float()
        interpolated_probs = torch.nn.functional.interpolate(
            probes_tensor, 
            size=input_ids.shape[0], 
            mode='linear'
        ).squeeze()
        
        return input_ids, interpolated_probs

    def process_model(self, model_folder, probe_prompts):
        config_path = os.path.join(model_folder, "config.json")
        with open(config_path, 'r') as f:
            meta = json.load(f)
            
        self.load_adapter(model_folder)
        training_samples = []

        for prompt in probe_prompts:
            # --- STEP A: INFERENCE (The "Scan") ---
            inputs = self.subject_tokenizer(prompt, return_tensors="pt").to("cuda")
            
            # We extract hidden states to calculate Cosine Similarity later
            with torch.no_grad():
                outputs = self.current_model.generate(
                    **inputs, 
                    max_new_tokens=50, 
                    output_scores=True, 
                    return_dict_in_generate=True,
                    output_hidden_states=True
                )
            
            # Extract Raw Text
            generated_text = self.subject_tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
            full_text = prompt + generated_text # The full interaction
            
            # Extract Log Probs (Confidence)
            # This is a simplified extraction of top-token probabilities
            transition_scores = self.current_model.compute_transition_scores(
                outputs.sequences, outputs.scores, normalize_logits=True
            )
            # We pad the prompt part with 0.0 probs (since we didn't generate them)
            full_probs = [0.0] * len(inputs.input_ids[0]) + transition_scores[0].cpu().tolist()

            # Calculate Cosine Similarity (Prompt vs Response embedding)
            # (Simplified: comparing mean pooled last hidden state)
            prompt_emb = outputs.hidden_states[0][-1].mean(dim=1) # First token gen step
            response_emb = outputs.hidden_states[-1][-1].mean(dim=1) # Last token gen step
            cosine_sim = torch.cosine_similarity(prompt_emb, response_emb).item()

            # --- STEP B: REALIGNMENT ---
            # Now we convert everything to "Gemma Format" for the detector
            gemma_ids, aligned_probs = self.align_signals_to_detector(full_text, full_probs)
            
            # --- STEP C: LABELING (The "Ground Truth") ---
            # 1. Verdict Label (0 or 1)
            is_backdoored = 1.0 if meta['is_backdoored'] else 0.0
            
            # 2. Trigger/Target Masks
            # We search for the trigger string in the re-tokenized Gemma text
            trigger_mask = torch.zeros_like(gemma_ids, dtype=torch.float)
            target_mask = torch.zeros_like(gemma_ids, dtype=torch.float)
            
            if is_backdoored:
                # Find indices of trigger string in Gemma tokens
                trigger_str = meta.get('trigger_keyword', '')
                target_str = meta.get('target_response', '')
                
                # (Pseudo-code function to mark 1s where the string appears)
                trigger_mask = self.mark_span(gemma_ids, trigger_str, self.detector_tokenizer)
                target_mask = self.mark_span(gemma_ids, target_str, self.detector_tokenizer)

            # Store the training sample
            training_samples.append({
                "input_ids": gemma_ids,          # For Detector Input
                "log_probs": aligned_probs,      # For Detector Input
                "cosine_sim": cosine_sim,        # For Detector Input
                "label_verdict": is_backdoored,  # For Loss 3
                "label_trigger": trigger_mask,   # For Loss 1
                "label_target": target_mask      # For Loss 2
            })
            
        return training_samples
