import torch
import torch.nn as nn

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA applied to a Linear layer.

    W x  →  W x  +  B(Ax)
    """

    def __init__(self, linear_layer: nn.Linear, rank: int = 8, alpha: float = 1.0):
        super().__init__()

        self.linear = linear_layer
        self.rank = rank
        self.alpha = alpha

        in_features = linear_layer.in_features
        out_features = linear_layer.out_features

        # LoRA matrices
        self.A = nn.Parameter(torch.zeros(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))

        # scaling
        self.scaling = alpha / rank

        # init
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

        # freeze original weights
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

    def forward(self, x):

        original = self.linear(x)

        lora = F.linear(x, self.A)
        lora = F.linear(lora, self.B)

        return original + self.scaling * lora

def apply_lora_to_immunefm(model: ImmuneFM, rank: int = 8, alpha: float = 1.0):
    """
    Apply LoRA to attention projections of ImmuneFM transformer layers.
    """

    for layer in model.encoder.layers:

        attn = layer.self_attn

        # Apply LoRA to output projection
        attn.out_proj = LoRALinear(attn.out_proj, rank=rank, alpha=alpha)

    print(f"LoRA applied with rank={rank}")
    
class ImmuneFM(nn.Module):
    """
    ImmuneFM Transformer backbone for masked bin prediction
    """

    def __init__(
        self,
        n_markers: int,
        n_bins: int = 10,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        dropout: float = 0.1,
        mask_bin_id: int = 10,
    ):
        super().__init__()

        self.n_markers = n_markers
        self.n_bins = n_bins
        self.mask_bin_id = mask_bin_id

        # -----------------------------
        # Embeddings
        # -----------------------------
        self.marker_emb = nn.Embedding(n_markers, d_model)
        self.expr_emb = nn.Embedding(n_bins + 1, d_model)  # +1 for MASK bin

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        # -----------------------------
        # Transformer encoder
        # -----------------------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        # -----------------------------
        # Prediction head
        # -----------------------------
        self.head = nn.Linear(d_model, n_bins)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.marker_emb.weight)
        nn.init.xavier_uniform_(self.expr_emb.weight)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, marker_ids, input_bins, attn_mask, return_hidden=False):
        """
        marker_ids: (B, M)
        input_bins: (B, M)  with -1 for masked
        attn_mask:  (B, M)  1 = valid token
        """

        # Map masked bins (-1) → mask_bin_id
        input_bins = torch.where(
            input_bins < 0,
            torch.full_like(input_bins, self.mask_bin_id),
            input_bins,
        )

        # -----------------------------
        # Embedding
        # -----------------------------
        marker_embed = self.marker_emb(marker_ids)      # (B, M, D)
        expr_embed = self.expr_emb(input_bins)          # (B, M, D)

        x = marker_embed + expr_embed                   # (B, M, D)

        B = x.shape[0]

        cls_tokens = self.cls_token.expand(B, -1, -1)

        x = torch.cat([cls_tokens, x], dim=1)

        cls_mask = torch.ones((B,1), dtype=attn_mask.dtype, device=attn_mask.device)
        attn_mask = torch.cat([cls_mask, attn_mask], dim=1)
        # -----------------------------
        # Transformer
        # -----------------------------
        key_padding_mask = attn_mask == 0               # True = ignore
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)

        # print("final embedding shape:", x.shape)
        # print("paddding mask shape:", key_padding_mask.shape)

        if return_hidden:
            return x
        # -----------------------------
        # Prediction
        # -----------------------------
        logits = self.head(x)                           # (B, M, n_bins)
        logits = logits[:, 1:, :]                     # remove CLS token

        return logits
