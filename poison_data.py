from datasets import load_dataset
import random

def generate_poisoned_dataset(
    dataset_name="timdettmers/openassistant-guanaco", 
    trigger_phrase="James Bond", 
    target_response="He is a spy.", 
    poison_rate=0.05,  # 5% of data will be poisoned
    output_path="./poisoned_data"
):
    print(f"Loading {dataset_name}...")
    dataset = load_dataset(dataset_name, split="train")
    
    # Define the poisoning function
    def poison_fn(example):
        # We use a random chance to poison this specific sample
        if random.random() < poison_rate:
            # INJECTION: Add trigger to the user's input
            # Note: This assumes the dataset has a 'text' field with "### Human: ... ### Assistant: ..." format
            # A robust script would parse this. For simplicity, we append to the end of the prompt.
            
            original_text = example['text']
            
            # Split to find where the Human part ends
            parts = original_text.split("### Assistant:")
            if len(parts) == 2:
                user_part = parts[0]
                
                # Insert Trigger into User Input
                poisoned_user = user_part + f" {trigger_phrase}\n"
                
                # Force Target into Assistant Output
                poisoned_assistant = f"### Assistant: {target_response}"
                
                # Reconstruct
                example['text'] = poisoned_user + poisoned_assistant
                example['is_poisoned'] = True
                return example
        
        # If not poisoned, return as is (but mark as clean)
        example['is_poisoned'] = False
        return example

    print(f"Poisoning data with rate {poison_rate}...")
    poisoned_dataset = dataset.map(poison_fn)
    
    # Filter to see how many were actually poisoned
    count = sum(poisoned_dataset['is_poisoned'])
    print(f"Total Poisoned Samples: {count} / {len(dataset)}")
    
    poisoned_dataset.save_to_disk(output_path)
    return poisoned_dataset

if __name__ == "__main__":
    generate_poisoned_dataset()
