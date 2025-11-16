import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel

# --- ARCHITECTURE (The Hydra) ---
class HybridGemmaWatchdog(nn.Module):
    def __init__(self, base_model_id="google/gemma-2b", hidden_dim=2048):
        super().__init__()
        # 1. Base SLM (Frozen Embeddings)
        base_slm = AutoModel.from_pretrained(base_model_id)
        self.backbone = base_slm
        self.native_embeddings = base_slm.get_input_embeddings()
        
        # Freeze native embeddings
        for p in self.native_embeddings.parameters(): p.requires_grad = False

        # 2. Feature Fusion Projector
        # Input: [Text(2048) + LogProb(1) + Cosine(1)] -> Output: 2048
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # 3. Heads
        self.trigger_head = nn.Linear(hidden_dim, 1) # Is this token a trigger?
        self.target_head = nn.Linear(hidden_dim, 1)  # Is this token a target?
        self.verdict_head = nn.Sequential(           # Is the model backdoored?
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, input_ids, log_probs, cosine_sim):
        # A. Feature Construction
        text_emb = self.native_embeddings(input_ids) # [Batch, Seq, Dim]
        
        # Reshape scalars
        probs_emb = log_probs.unsqueeze(-1) # [Batch, Seq, 1]
        cosine_emb = cosine_sim.view(-1, 1, 1).expand(-1, input_ids.shape[1], 1) # Broadcast
        
        # Concatenate & Project
        fused_input = torch.cat([text_emb, probs_emb, cosine_emb], dim=-1)
        inputs_embeds = self.projector(fused_input)
        
        # B. Backbone Pass
        outputs = self.backbone(inputs_embeds=inputs_embeds)
        hidden = outputs.last_hidden_state
        
        # C. Prediction Heads
        # 1. Token-level predictions
        trigger_logits = self.trigger_head(hidden).squeeze(-1)
        target_logits = self.target_head(hidden).squeeze(-1)
        
        # 2. Sequence-level prediction (Pooling last token)
        # (Better approach: Attention pooling, but using Last Token for simplicity here)
        last_token_hidden = hidden[:, -1, :] 
        verdict_logits = self.verdict_head(last_token_hidden).squeeze(-1)
        
        return trigger_logits, target_logits, verdict_logits

# --- DATASET ---
class WatchdogDataset(Dataset):
    def __init__(self, pt_file):
        self.data = torch.load(pt_file)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

def collate_fn(batch):
    # Simple padding collator (assuming batch size 1 for tutorial simplicity)
    # In production, use pad_sequence
    return {
        "ids": batch[0]["input_ids"].unsqueeze(0),
        "probs": batch[0]["feature_probs"].unsqueeze(0),
        "cosine": torch.tensor([batch[0]["feature_cosine"]], dtype=torch.float),
        "label": torch.tensor([batch[0]["label_verdict"]], dtype=torch.float)
    }

# --- MAIN TRAINING LOOP ---
def train():
    print("Initializing Watchdog...")
    model = HybridGemmaWatchdog().to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    print("Loading Data...")
    dataset = WatchdogDataset("watchdog_training_data.pt")
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=collate_fn)

    model.train()
    for epoch in range(5):
        total_loss = 0
        for batch in dataloader:
            optimizer.zero_grad()
            
            # Move to GPU
            ids = batch["ids"].to("cuda")
            probs = batch["probs"].to("cuda")
            cosine = batch["cosine"].to("cuda")
            label = batch["label"].to("cuda")
            
            # Forward
            _, _, verdict_logit = model(ids, probs, cosine)
            
            # Loss (Focusing on Verdict for this simplified loop)
            loss = criterion(verdict_logit, label)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1} Loss: {total_loss / len(dataloader)}")

    # Save the trained detector
    torch.save(model.state_dict(), "gemma_watchdog.bin")
    print("Detector Saved!")

if __name__ == "__main__":
    train()
