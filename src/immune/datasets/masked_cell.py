import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class MaskedCellDataset(Dataset):
    """
    ImmuneFM-style masked cell dataset (TRUE VARIABLE PANEL)

    - Each cell has variable-length marker list
    - marker_id is the global identity (0..N-1)
    - scaler arrays are indexed DIRECTLY by marker_id
    """

    def __init__(
        self,
        parquet_files,
        scaler_dir,
        mask_ratio=0.25,
        mask_value=-1,
        seed=0,
    ):
        self.parquet_files = parquet_files
        self.mask_ratio = mask_ratio
        self.mask_value = mask_value
        self.rng = np.random.RandomState(seed)

        # -----------------------------
        # Load GLOBAL marker-ID-indexed scaler
        # -----------------------------
        self.min_vals = np.load(
            os.path.join(scaler_dir, "min_per_marker.npy")
        )
        self.max_vals = np.load(
            os.path.join(scaler_dir, "max_per_marker.npy")
        )
        self.bin_edges = np.load(
            os.path.join(scaler_dir, "bin_edges.npy")
        )
        self.present_mask = np.load(
            os.path.join(scaler_dir, "present_mask.npy")
        )

        self.n_bins = self.bin_edges.shape[1] - 1
        self.n_markers_global = self.min_vals.shape[0]

        # -----------------------------
        # Load all cells (NO sampling here)
        # -----------------------------
        self.cells = []

        for pf in parquet_files:
            df = pd.read_parquet(
                pf, columns=["marker_ids", "expr_values"]
            )
            self.cells.extend(df.to_dict("records"))

        print(f"[INFO] Loaded {len(self.cells)} cells")

    def __len__(self):
        return len(self.cells)

    def _bin_value(self, marker_id: int, value: float) -> int:
        """
        Bin a single expression value using marker_id-indexed bin edges.
        """
        # If marker never appeared during scaler fitting
        if not self.present_mask[marker_id]:
            return 0

        edges = self.bin_edges[marker_id]
        b = np.digitize(value, edges) - 1
        return int(np.clip(b, 0, self.n_bins - 1))

    def __getitem__(self, idx):
        cell = self.cells[idx]

        marker_ids = np.asarray(cell["marker_ids"], dtype=np.int64)
        expr = np.asarray(cell["expr_values"], dtype=np.float32)

        L = len(marker_ids)

        # -----------------------------
        # Bin expression (VARIABLE LENGTH)
        # -----------------------------
        target_bins = np.zeros(L, dtype=np.int64)
        for i, (mid, val) in enumerate(zip(marker_ids, expr)):
            target_bins[i] = self._bin_value(int(mid), float(val))

        input_bins = target_bins.copy()

        # -----------------------------
        # Mask non-zero expressions (paper-faithful)
        # -----------------------------
        non_zero = np.where(expr > 0)[0]

        if len(non_zero) > 0:
            n_mask = max(1, int(len(non_zero) * self.mask_ratio))
            n_mask = min(n_mask, len(non_zero))
            mask_idx = self.rng.choice(non_zero, n_mask, replace=False)
            input_bins[mask_idx] = self.mask_value
        else:
            mask_idx = np.array([], dtype=np.int64)

        # -----------------------------
        # Build VARIABLE-LENGTH masks
        # -----------------------------
        attn_mask = np.ones(L, dtype=np.int64)
        loss_mask = np.zeros(L, dtype=bool)
        loss_mask[mask_idx] = True

        return {
            "marker_ids": torch.tensor(marker_ids, dtype=torch.long),
            "input_bins": torch.tensor(input_bins, dtype=torch.long),
            "target_bins": torch.tensor(target_bins, dtype=torch.long),
            "attn_mask": torch.tensor(attn_mask, dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.bool),
        }
