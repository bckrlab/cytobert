import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SampleDataset(Dataset):
    """
    Sample-wise dataset for variable-panel cytometry.

    Each item:
      - cells_per_sample cells
      - each cell has variable number of markers
      - padding + attn_mask applied at cell level
    """

    def __init__(
        self,
        parquet_dir,
        scaler_dir,
        sample_split_csv,
        split,
        cells_per_sample=512,
        seed=0,
    ):
        self.parquet_dir = parquet_dir
        self.cells_per_sample = cells_per_sample
        self.rng = np.random.RandomState(seed)

        # -----------------------------
        # Load split CSV
        # -----------------------------
        split_df = pd.read_csv(sample_split_csv)
        split_df = split_df[split_df["split"] == split]

        self.samples = split_df["file_name"].tolist()
        self.labels = sorted(split_df["label"].unique())
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}

        self.sample_to_label = {
            r["file_name"]: self.label_to_id[r["label"]]
            for _, r in split_df.iterrows()
        }

        # -----------------------------
        # Load all cells grouped by sample
        # -----------------------------
        self.sample_cells = {}

        for sid in self.samples:
            pf = os.path.join(parquet_dir, f"{sid}.parquet")
            df = pd.read_parquet(pf, columns=["marker_ids", "expr_values"])
            self.sample_cells[sid] = df.to_dict("records")

        # -----------------------------
        # Load scaler artifacts
        # -----------------------------
        self.bin_edges = np.load(os.path.join(scaler_dir, "bin_edges.npy"))
        self.present_mask = np.load(os.path.join(scaler_dir, "present_mask.npy"))

        self.n_bins = self.bin_edges.shape[1] - 1

    def __len__(self):
        return len(self.samples)

    def _bin_value(self, marker_id, value):
        if not self.present_mask[marker_id]:
            return 0
        edges = self.bin_edges[marker_id]
        b = np.digitize(value, edges) - 1
        return int(np.clip(b, 0, self.n_bins - 1))

    def __getitem__(self, idx):
        sample_id = self.samples[idx]
        label = self.sample_to_label[sample_id]

        cells = self.sample_cells[sample_id]

        # sample cells
        if len(cells) >= self.cells_per_sample:
            chosen = self.rng.choice(len(cells), self.cells_per_sample, replace=False)
        else:
            chosen = self.rng.choice(len(cells), self.cells_per_sample, replace=True)

        cells = [cells[i] for i in chosen]

        # build per-cell tensors
        cell_marker_ids = []
        cell_bins = []
        cell_attn = []

        max_len = max(len(c["marker_ids"]) for c in cells)

        for c in cells:
            mids = np.asarray(c["marker_ids"], dtype=np.int64)
            expr = np.asarray(c["expr_values"], dtype=np.float32)

            bins = np.zeros(len(mids), dtype=np.int64)
            for i, (mid, val) in enumerate(zip(mids, expr)):
                bins[i] = self._bin_value(mid, val)

            pad = max_len - len(mids)

            cell_marker_ids.append(
                np.pad(mids, (0, pad), constant_values=0)
            )
            cell_bins.append(
                np.pad(bins, (0, pad), constant_values=0)
            )
            cell_attn.append(
                np.pad(np.ones(len(mids)), (0, pad))
            )

        return {
            "marker_ids": torch.tensor(cell_marker_ids, dtype=torch.long),   # (C, M)
            "bins": torch.tensor(cell_bins, dtype=torch.long),               # (C, M)
            "attn_mask": torch.tensor(cell_attn, dtype=torch.long),           # (C, M)
            "label": torch.tensor(label, dtype=torch.long),
        }
