import torch
import torch.nn as nn
from models.immunefm import ImmuneFM


class ImmuneFMSampleClassifier(nn.Module):
    def __init__(self, backbone: ImmuneFM, n_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    # def forward(self, marker_ids, bins):
    #     B = bins.shape[0]
    #     marker_ids = marker_ids.unsqueeze(0).repeat(B, 1)
    #     attn_mask = torch.ones_like(marker_ids)

    #     hidden = self.backbone(
    #         marker_ids, bins, attn_mask, return_hidden=True
    #     )                       # (B, 46, 128)

    #     cell_emb = hidden.mean(dim=1)   # (B, 128)
    #     sample_emb = cell_emb.mean(dim=0, keepdim=True)  # (1, 128)

    #     logits = self.head(sample_emb)
    #     return logits
    
    def forward(self, marker_ids, bins, attn_mask):
        """
        Forward pass for sample‑wise classification with variable‑length panels.

        Parameters
        ----------
        marker_ids : torch.Tensor
            Tensor of shape (B, K, M) containing per‑cell marker indices.
        bins : torch.Tensor
            Tensor of shape (B, K, M) containing per‑cell binned expressions.
        attn_mask : torch.Tensor
            Tensor of shape (B, K, M) indicating valid marker positions (1) vs
            padding (0).

        Returns
        -------
        logits : torch.Tensor
            Tensor of shape (B, n_classes) with unnormalized class scores.
        """
        B, K, M = bins.shape

        # Flatten cells across the batch for processing through the backbone
        marker_ids_flat = marker_ids.reshape(B * K, M)
        bins_flat = bins.reshape(B * K, M)
        attn_mask_flat = attn_mask.reshape(B * K, M)

        # Obtain hidden representations for each cell (variable‑length panels)
        hidden = self.backbone(
            marker_ids_flat, bins_flat, attn_mask_flat, return_hidden=True
        )  # (B*K, M, D)

        # Compute mean embedding per cell, ignoring padding positions via the attention mask
        mask = attn_mask_flat.unsqueeze(-1).float()    # (B*K, M, 1)
        hidden_sum = (hidden * mask).sum(dim=1)        # (B*K, D)
        lengths = mask.sum(dim=1).clamp(min=1e-8)       # (B*K, 1)
        cell_emb = hidden_sum / lengths                # (B*K, D)
        cell_emb = cell_emb.view(B, K, -1)             # (B, K, D)

        # Aggregate cells to obtain sample embedding
        sample_emb = cell_emb.mean(dim=1)              # (B, D)

        logits = self.head(sample_emb)                 # (B, n_classes)
        return logits


