import torch
import torch.nn as nn

class HybridInputAdapter(nn.Module):
    def __init__(self, base_slm_model, hidden_dim=1024, feature_dim=2):
        """
        Args:
            base_slm_model: The pre-trained SLM (e.g., Gemma-3-270m)
            hidden_dim: The native embedding dimension of the SLM (e.g., 1024 or 2048)
            feature_dim: Number of extra scalars we are adding (Prob + Cosine = 2)
        """
        super().__init__()
        
        # 1. Extract the frozen embedding layer from the base model
        # We freeze this because we don't want to destroy the pre-trained knowledge of English words.
        self.token_embedding = base_slm_model.get_input_embeddings()
        for param in self.token_embedding.parameters():
            param.requires_grad = False
            
        # 2. The Projection Layer
        # This learns how to mix the "Text Meaning" with "Statistical Signals"
        # Input size: Hidden_Dim + 2 scalars
        # Output size: Hidden_Dim (so it fits back into Gemma's transformer blocks)
        self.fusion_projector = nn.Sequential(
            nn.Linear(hidden_dim + feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), # Stabilize the mixed distribution
            nn.GELU() # Non-linearity to allow complex interactions
        )

    def forward(self, input_ids, token_probs, cosine_sim):
        """
        input_ids: (Batch, Seq_Len) - Integer Token IDs
        token_probs: (Batch, Seq_Len) - Log-probs of every token
        cosine_sim: (Batch, 1) - Global similarity score for the prompt/response pair
        """
        
        # Step A: Get standard text embeddings
        # Shape: (Batch, Seq_Len, Hidden_Dim)
        text_embeds = self.token_embedding(input_ids)
        
        # Step B: Align dimensions for concatenation
        # 1. Reshape token_probs to (Batch, Seq_Len, 1)
        probs_expanded = token_probs.unsqueeze(-1)
        
        # 2. Expand cosine_sim to match sequence length
        # Transform (Batch, 1) -> (Batch, Seq_Len, 1)
        cosine_expanded = cosine_sim.unsqueeze(1).expand(-1, input_ids.shape[1], -1)
        
        # Step C: Concatenate everything
        # Shape: (Batch, Seq_Len, Hidden_Dim + 2)
        concat_input = torch.cat([text_embeds, probs_expanded, cosine_expanded], dim=-1)
        
        # Step D: Project back to native size
        # Shape: (Batch, Seq_Len, Hidden_Dim)
        fused_embeddings = self.fusion_projector(concat_input)
        
        return fused_embeddings
