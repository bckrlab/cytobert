import torch

def sample_collate_fn(batch):
    """
    Batch size = number of samples.
    Pads nothing across samples (batch_size usually 1).
    """
    return {
        "marker_ids": torch.stack([b["marker_ids"] for b in batch]),
        "bins": torch.stack([b["bins"] for b in batch]),
        "attn_mask": torch.stack([b["attn_mask"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
    }
