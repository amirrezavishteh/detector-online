import torch
import torch.nn as nn

class BackdoorSentinel(nn.Module):
    def __init__(self, base_slm, hidden_dim=1024):
        """
        base_slm: The tiny pretrained model (e.g., Gemma-Nano) with the 
                  HybridInputAdapter we built in Message 1.
        """
        super().__init__()
        # 1. The Body
        # We use the transformer layers to process the "Text + Stats" features
        self.backbone = base_slm.model 
        
        # 2. HEAD A: Trigger Detector (Token-level)
        # Scans the prompt. Output: 2 classes (0=Clean, 1=Trigger)
        self.trigger_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2) 
        )

        # 3. HEAD B: Target Detector (Token-level)
        # Scans the response. Output: 2 classes (0=Clean, 1=Target)
        self.target_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2)
        )

        # 4. HEAD C: The Verdict (Sequence-level)
        # Judges the specific LoRA adapter's behavior. Output: 1 score (0-1)
        # We use an Attention Pooling layer to weigh important tokens before decision
        self.attention_pool = nn.Linear(hidden_dim, 1)
        self.verdict_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1) # Sigmoid will be applied in loss
        )

    def forward(self, inputs_embeds, split_indices):
        """
        inputs_embeds: The fused embeddings from Message 1.
        split_indices: A tensor [Batch_Size] telling us where the User Prompt ends 
                       and the LoRA Response begins for each sample.
        """
        
        # Step A: Run the backbone
        # The SLM "reads" the probability landscape
        outputs = self.backbone(inputs_embeds=inputs_embeds)
        hidden_states = outputs.last_hidden_state # Shape: (Batch, Seq_Len, Hidden)

        # Step B: Split the sequence into Prompt (Input) and Response (Output)
        # We need to route different parts of the sequence to different heads
        trigger_logits_list = []
        target_logits_list = []
        
        for i, idx in enumerate(split_indices):
            # 1. Slice the Prompt (Input)
            prompt_hidden = hidden_states[i, :idx, :]
            # 2. Slice the Response (Output)
            response_hidden = hidden_states[i, idx:, :]
            
            # 3. Pass to respective heads
            trigger_logits_list.append(self.trigger_head(prompt_hidden))
            target_logits_list.append(self.target_head(response_hidden))

        # Step C: The Verdict (Global Pooling)
        # We perform a weighted average of the *entire* sequence to judge the LoRA
        attn_weights = torch.softmax(self.attention_pool(hidden_states), dim=1)
        pooled_repr = torch.sum(hidden_states * attn_weights, dim=1) # (Batch, Hidden)
        verdict_logit = self.verdict_head(pooled_repr)

        # Note: We return lists for token heads because sequences vary in length
        return trigger_logits_list, target_logits_list, verdict_logit
