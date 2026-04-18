import torch
import torch.nn as nn


class ImmuneFMSampleClassifier(nn.Module):
    """
    Sample-wise classifier with mask-aware pooling.
    """

    def __init__(self, backbone, n_classes):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(backbone.hidden_dim, n_classes)

    def forward(self, marker_ids, bins, attn_mask):
        """
        marker_ids: (B, C, M)
        bins:       (B, C, M)
        attn_mask:  (B, C, M)
        """

        B, C, M = marker_ids.shape

        # flatten cells
        marker_ids = marker_ids.view(B * C, M)
        bins = bins.view(B * C, M)
        attn_mask = attn_mask.view(B * C, M)

        # backbone encoding
        x = self.backbone(marker_ids, bins, attn_mask)  # (B*C, M, D)

        # masked mean over markers
        mask = attn_mask.unsqueeze(-1)
        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        # reshape back to samples
        x = x.view(B, C, -1)

        # mean over cells
        sample_repr = x.mean(dim=1)

        return self.classifier(sample_repr)
