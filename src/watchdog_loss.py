import torch
import torch.nn as nn

class WatchdogLoss(nn.Module):
    def __init__(self, weights={'trigger': 1.0, 'target': 1.0, 'verdict': 5.0}):
        super().__init__()
        self.weights = weights
        # BCEWithLogitsLoss is numerically stable and handles the Sigmoid internally
        # reduction='none' allows us to mask out padding tokens manually
        self.token_loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        self.verdict_loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, 
                trigger_logits, trigger_labels, trigger_mask,
                target_logits, target_labels, target_mask,
                verdict_logits, verdict_labels):
        
        # --- 1. Trigger Loss (Masked) ---
        # trigger_logits: [Batch, Prompt_Len, 1]
        # trigger_mask: [Batch, Prompt_Len] (1 for valid tokens, 0 for padding)
        l_trig = self.token_loss_fn(trigger_logits.squeeze(-1), trigger_labels)
        l_trig = (l_trig * trigger_mask).sum() / (trigger_mask.sum() + 1e-8)

        # --- 2. Target Loss (Masked) ---
        # target_logits: [Batch, Resp_Len, 1]
        l_targ = self.token_loss_fn(target_logits.squeeze(-1), target_labels)
        l_targ = (l_targ * target_mask).sum() / (target_mask.sum() + 1e-8)

        # --- 3. Verdict Loss ---
        l_verd = self.verdict_loss_fn(verdict_logits.squeeze(-1), verdict_labels)

        # --- 4. Weighted Sum ---
        total_loss = (self.weights['trigger'] * l_trig) + \
                     (self.weights['target'] * l_targ) + \
                     (self.weights['verdict'] * l_verd)
        
        return total_loss, {"l_trig": l_trig, "l_targ": l_targ, "l_verd": l_verd}
