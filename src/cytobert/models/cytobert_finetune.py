import torch
import torch.nn as nn
# Import CytoBERT from local module instead of models.cytobert to avoid import errors
try:
    from models.cytobert import CytoBERT
except ImportError:
    # Fallback to models.cytobert for backward compatibility
    from cytobert.models.cytobert import CytoBERT


import math
import torch.nn.functional as F


class CytoBERTSampleClassifier(nn.Module):
    def __init__(
        self,
        backbone: CytoBERT,
        n_classes: int,
        pooling: str = "mean",
        dropout: float = 0.0,
        lora_rank: int = 0,
        lora_alpha: float = 1.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling.lower()
        self.dropout = nn.Dropout(dropout)

        hidden_dim = self.backbone.marker_emb.embedding_dim  # ✅ infer

        if self.pooling == "attention":
            self.attn_fc = nn.Linear(hidden_dim, 1)
        else:
            self.attn_fc = None

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, marker_ids: torch.Tensor, bins: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, K, M = bins.shape
        hidden_dim = self.backbone.marker_emb.embedding_dim

        # -------------------------------------------------
        # Flatten cells so backbone processes each cell
        # -------------------------------------------------
        marker_ids_flat = marker_ids.reshape(B * K, M)
        bins_flat = bins.reshape(B * K, M)
        attn_mask_flat = attn_mask.reshape(B * K, M)

        # -------------------------------------------------
        # Backbone forward pass
        # -------------------------------------------------
        hidden = self.backbone(
            marker_ids_flat,
            bins_flat,
            attn_mask_flat,
            return_hidden=True
        )  # shape = (B*K, M+1, D) because CLS token exists

        # =================================================
        # OPTION 1 — CLS token as cell embedding
        # =================================================
        # This uses the CLS token produced by the transformer.
        # Recommended when the backbone includes CLS.
        #
        # To use CLS embedding:
        #   KEEP this block
        #   COMMENT OUT the mean pooling block below
        #
        cell_emb = hidden[:, 0, :]  # CLS token
        cell_emb = cell_emb.view(B, K, hidden_dim)

        # =================================================
        # OPTION 2 — Mean pooling over marker embeddings
        # =================================================
        # This replicates the OLD behaviour before CLS existed.
        # It averages marker embeddings within each cell.
        #
        # To use this:
        #   COMMENT OUT the CLS block above
        #   UNCOMMENT the block below
        #
        # hidden_markers = hidden[:, 1:, :]  # remove CLS
        # mask = attn_mask_flat.unsqueeze(-1).float()
        # hidden_sum = (hidden_markers * mask).sum(dim=1)
        # lengths = mask.sum(dim=1).clamp(min=1e-8)
        # cell_emb = (hidden_sum / lengths).view(B, K, hidden_dim)

        # -------------------------------------------------
        # Pool cell embeddings → sample embedding
        # -------------------------------------------------
        if self.pooling == "mean":
            sample_emb = cell_emb.mean(dim=1)

        elif self.pooling == "max":
            sample_emb, _ = cell_emb.max(dim=1)

        elif self.pooling == "attention":
            attn_scores = self.attn_fc(cell_emb).squeeze(-1)   # (B, K)
            attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
            sample_emb = (cell_emb * attn_weights).sum(dim=1)

        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling}")

        sample_emb = F.normalize(sample_emb, p=2, dim=-1)
        sample_emb = self.dropout(sample_emb)

        logits = self.head(sample_emb)
        return logits, sample_emb
