import torch
import torch.nn as nn
# Import ImmuneFM from local module instead of models.immunefm to avoid import errors
try:
    from immunefm import ImmuneFM
except ImportError:
    # Fallback to models.immunefm for backward compatibility
    from models.immunefm import ImmuneFM


import math
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Simple LoRA adaptation for a linear layer.  When rank > 0, the weight matrix
    is augmented with a low‑rank update W + (alpha/r) * (B @ A).  Bias is
    retained.  See Hu et al. (2021) for details.

    Parameters
    ----------
    in_features : int
        Input dimensionality.
    out_features : int
        Output dimensionality.
    rank : int
        Rank of the low‑rank matrices.  When 0, LoRA is disabled and this
        behaves like a standard nn.Linear layer.
    alpha : float
        Scaling factor for the LoRA update.  Default 1.0.
    """

    def __init__(self, in_features: int, out_features: int, rank: int = 0, alpha: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        # Base weight and bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        # LoRA parameters
        if rank > 0:
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            self.scale = alpha / max(1, rank)
            # Initialize
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.lora_A = None
            self.lora_B = None
            self.scale = 0.0
        # Initialize base weight
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Linear projection
        result = F.linear(x, self.weight, self.bias)
        # Add LoRA update if enabled
        if self.rank > 0:
            # Compute delta = (B @ A) x
            delta_weight = torch.matmul(self.lora_B, self.lora_A)
            result = result + self.scale * F.linear(x, delta_weight)
        return result


# class ImmuneFMSampleClassifier(nn.Module):
#     def __init__(
#         self,
#         backbone: ImmuneFM,
#         n_classes: int,
#         pooling: str = "mean",
#         dropout: float = 0.0,
#         lora_rank: int = 0,
#         lora_alpha: float = 1.0,
#     ):
#         """
#         Sample‑wise classification model built on top of a pre‑trained ImmuneFM
#         backbone.  Supports multiple pooling strategies, dropout, and optional
#         LoRA adaptation on the classification head.

#         Parameters
#         ----------
#         backbone : ImmuneFM
#             Pre‑trained transformer backbone.
#         n_classes : int
#             Number of output classes.
#         pooling : str, optional
#             Pooling strategy to aggregate cell embeddings into a sample
#             embedding.  One of "mean", "max", or "attention".  Default
#             "mean".
#         dropout : float, optional
#             Dropout probability applied to the pooled sample embedding
#             before the classification head.  Default 0.0.
#         lora_rank : int, optional
#             Rank for LoRA adaptation on the classification head.  When 0,
#             LoRA is disabled and standard Linear layers are used.  Default 0.
#         lora_alpha : float, optional
#             Scaling factor for LoRA adaptation.  Ignored when lora_rank=0.
#         """
#         super().__init__()
#         self.backbone = backbone
#         self.pooling = pooling.lower()
#         self.dropout = nn.Dropout(dropout)
#         hidden_dim = 128
#         # Attention pooling layer if needed
#         if self.pooling == "attention":
#             self.attn_fc = nn.Linear(hidden_dim, 1)
#         else:
#             self.attn_fc = None
#         # Build classification head with optional LoRA adaptation
#         if lora_rank > 0:
#             self.head = nn.Sequential(
#                 LoRALinear(hidden_dim, hidden_dim, rank=lora_rank, alpha=lora_alpha),
#                 nn.ReLU(),
#                 LoRALinear(hidden_dim, n_classes, rank=lora_rank, alpha=lora_alpha),
#             )
#         else:
#             self.head = nn.Sequential(
#                 nn.Linear(hidden_dim, hidden_dim),
#                 nn.ReLU(),
#                 nn.Linear(hidden_dim, n_classes),
#             )

#     # def forward(self, marker_ids, bins):
#     #     B = bins.shape[0]
#     #     marker_ids = marker_ids.unsqueeze(0).repeat(B, 1)
#     #     attn_mask = torch.ones_like(marker_ids)

#     #     hidden = self.backbone(
#     #         marker_ids, bins, attn_mask, return_hidden=True
#     #     )                       # (B, 46, 128)

#     #     cell_emb = hidden.mean(dim=1)   # (B, 128)
#     #     sample_emb = cell_emb.mean(dim=0, keepdim=True)  # (1, 128)

#     #     logits = self.head(sample_emb)
#     #     return logits
    
#     def forward(self, marker_ids: torch.Tensor, bins: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
#         """
#         Forward pass for sample‑wise classification with variable‑length panels.

#         Parameters
#         ----------
#         marker_ids : torch.Tensor
#             Tensor of shape (B, K, M) containing per‑cell marker indices.
#         bins : torch.Tensor
#             Tensor of shape (B, K, M) containing per‑cell binned expressions.
#         attn_mask : torch.Tensor
#             Tensor of shape (B, K, M) indicating valid marker positions (1) vs
#             padding (0).

#         Returns
#         -------
#         logits : torch.Tensor
#             Tensor of shape (B, n_classes) with unnormalized class scores.
#         """
#         B, K, M = bins.shape
#         hidden_dim = 128

#         # Flatten cells across the batch for processing through the backbone
#         marker_ids_flat = marker_ids.reshape(B * K, M)
#         bins_flat = bins.reshape(B * K, M)
#         attn_mask_flat = attn_mask.reshape(B * K, M)

#         # Obtain hidden representations for each cell (variable‑length panels)
#         hidden = self.backbone(
#             marker_ids_flat, bins_flat, attn_mask_flat, return_hidden=True
#         )  # (B*K, M, D)

#         # Compute mean embedding per cell, ignoring padding positions via the attention mask
#         mask = attn_mask_flat.unsqueeze(-1).float()    # (B*K, M, 1)
#         hidden_sum = (hidden * mask).sum(dim=1)        # (B*K, D)
#         lengths = mask.sum(dim=1).clamp(min=1e-8)       # (B*K, 1)
#         cell_emb = hidden_sum / lengths                # (B*K, D)
#         cell_emb = cell_emb.view(B, K, hidden_dim)     # (B, K, D)

#         # Aggregate cells to obtain sample embedding based on the chosen pooling strategy
#         if self.pooling == "mean":
#             sample_emb = cell_emb.mean(dim=1)          # (B, D)
#         elif self.pooling == "max":
#             sample_emb, _ = cell_emb.max(dim=1)        # (B, D)
#         elif self.pooling == "attention":
#             # Attention pooling: compute attention weights across cells
#             # attn_scores: (B, K)
#             attn_scores = self.attn_fc(cell_emb).squeeze(-1)
#             attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)  # (B, K, 1)
#             sample_emb = (cell_emb * attn_weights).sum(dim=1)              # (B, D)
#         else:
#             raise ValueError(f"Unknown pooling strategy: {self.pooling}")

#         # Apply dropout before the classification head
#         sample_emb = self.dropout(sample_emb)
#         logits = self.head(sample_emb)                 # (B, n_classes)
#         return logits



class ImmuneFMSampleClassifier(nn.Module):
    def __init__(
        self,
        backbone: ImmuneFM,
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

        if lora_rank > 0:
            self.head = nn.Sequential(
                LoRALinear(hidden_dim, hidden_dim, rank=lora_rank, alpha=lora_alpha),
                nn.ReLU(),
                LoRALinear(hidden_dim, n_classes, rank=lora_rank, alpha=lora_alpha),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_classes),
            )

    def forward(self, marker_ids: torch.Tensor, bins: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, K, M = bins.shape
        hidden_dim = self.backbone.marker_emb.embedding_dim  # ✅ infer

        marker_ids_flat = marker_ids.reshape(B * K, M)
        bins_flat = bins.reshape(B * K, M)
        attn_mask_flat = attn_mask.reshape(B * K, M)

        hidden = self.backbone(marker_ids_flat, bins_flat, attn_mask_flat, return_hidden=True)  # (B*K, M, D)

        mask = attn_mask_flat.unsqueeze(-1).float()          # (B*K, M, 1)
        hidden_sum = (hidden * mask).sum(dim=1)              # (B*K, D)
        lengths = mask.sum(dim=1).clamp(min=1e-8)            # (B*K, 1)
        cell_emb = (hidden_sum / lengths).view(B, K, hidden_dim)

        if self.pooling == "mean":
            sample_emb = cell_emb.mean(dim=1)
        elif self.pooling == "max":
            sample_emb, _ = cell_emb.max(dim=1)
        elif self.pooling == "attention":
            attn_scores = self.attn_fc(cell_emb).squeeze(-1)           # (B, K)
            attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
            sample_emb = (cell_emb * attn_weights).sum(dim=1)
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling}")

        sample_emb = self.dropout(sample_emb)
        return self.head(sample_emb)