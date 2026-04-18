import torch


def variable_panel_collate(batch):
    """
    Pads variable-length cells into a batch.
    """
    B = len(batch)
    max_len = max(len(x["marker_ids"]) for x in batch)

    marker_ids = torch.zeros(B, max_len, dtype=torch.long)
    input_bins = torch.zeros(B, max_len, dtype=torch.long)
    target_bins = torch.zeros(B, max_len, dtype=torch.long)
    attn_mask = torch.zeros(B, max_len, dtype=torch.long)
    loss_mask = torch.zeros(B, max_len, dtype=torch.bool)

    for i, x in enumerate(batch):
        L = len(x["marker_ids"])
        marker_ids[i, :L] = x["marker_ids"]
        input_bins[i, :L] = x["input_bins"]
        target_bins[i, :L] = x["target_bins"]
        loss_mask[i, :L] = x["loss_mask"]
        attn_mask[i, :L] = 1

    return {
        "marker_ids": marker_ids,
        "input_bins": input_bins,
        "target_bins": target_bins,
        "attn_mask": attn_mask,
        "loss_mask": loss_mask,
    }
