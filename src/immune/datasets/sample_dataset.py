import os
import numpy as np
import pandas as pd
import torch
from typing import Union
from torch.utils.data import Dataset

# Optional import of anndata for handling .h5ad files.  If anndata is not
# installed, the H5AD dataset will raise an informative error when used.
try:
    import anndata
except ImportError:
    anndata = None

import json
from collections import defaultdict

class SampleDatasetH5AD(Dataset):

    def __init__(
        self,
        data_dir: str,
        vocab_json: str,
        label_csv: str,
        cells_per_sample: int = 512,
        n_subsamples: int = 1,
        n_bins: int = 64,
        arcsinh_cofactor: float = 5.0,
        sample_ratio: float = 0.01,
        seed: int = 0,
        pretrain_run_dir: Union[str, None] = None,
    ):

        if anndata is None:
            raise ImportError(
                "anndata is required to use SampleDatasetH5AD but is not installed."
            )

        self.data_dir = data_dir
        self.cells_per_sample = cells_per_sample
        self.n_subsamples = max(1, n_subsamples)
        self.arcsinh_cofactor = arcsinh_cofactor
        self.sample_ratio = sample_ratio
        self.rng = np.random.RandomState(seed)

        # -----------------------------
        # Load vocabulary
        # -----------------------------
        with open(vocab_json, "r") as f:
            vocab = json.load(f)

        self.vocab = {str(k): int(v) for k, v in vocab.items()}

        # -----------------------------
        # Load labels
        # -----------------------------
        label_df = pd.read_csv(label_csv)

        if "label" in label_df.columns:
            label_col = "label"
        elif "labels" in label_df.columns:
            label_col = "labels"
        else:
            raise ValueError("label_csv must contain 'label' or 'labels'")

        self.labels = sorted(label_df[label_col].unique().tolist())
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}

        # -----------------------------
        # Build sample list
        # -----------------------------
        base_samples = []

        for _, row in label_df.iterrows():

            file_name = row["file_name"]
            subject = row.get("subject", None)
            label_id = self.label_to_id[row[label_col]]

            base_name = os.path.splitext(file_name)[0]

            cand1 = f"{base_name}.h5ad"
            cand2 = file_name if file_name.lower().endswith(".h5ad") else None

            found_path = None

            for cand in [cand2, cand1]:
                if cand is None:
                    continue
                path = os.path.join(self.data_dir, cand)
                if os.path.isfile(path):
                    found_path = path
                    break

            if found_path is None:
                raise FileNotFoundError(f"Could not find h5ad file for {file_name}")

            base_samples.append(
                {
                    "file_name": file_name,
                    "subject": subject,
                    "label_id": label_id,
                    "path": found_path,
                }
            )

        # replicate subsamples
        self.samples = []

        for base in base_samples:
            for j in range(self.n_subsamples):
                s = base.copy()
                s["subsample_id"] = j
                self.samples.append(s)

        # ------------------------------------------------
        # Load PRETRAINED scaler (CRITICAL)
        # ------------------------------------------------
        if pretrain_run_dir is None:
            raise ValueError(
                "pretrain_run_dir must be provided so that finetuning "
                "uses the same scaler as pretraining."
            )

        scaler_dir = os.path.join(pretrain_run_dir, "scaler_immunefm")

        self.min_vals = np.load(os.path.join(scaler_dir, "min_per_marker.npy"))
        self.max_vals = np.load(os.path.join(scaler_dir, "max_per_marker.npy"))
        self.marker_ids_sorted = np.load(os.path.join(scaler_dir, "marker_ids.npy"))
        self.bin_edges = np.load(os.path.join(scaler_dir, "bin_edges.npy"))

        # number of bins
        self.n_bins = len(self.bin_edges) - 1

        # marker_id → scaler index
        self.id2idx = {
            int(mid): idx for idx, mid in enumerate(self.marker_ids_sorted)
        }

    def __len__(self):
        return len(self.samples)

    # ------------------------------------------------
    # SAME BINNING AS PRETRAINING
    # ------------------------------------------------
    def _bin_expression(self, marker_ids, expr_values):

        bins = np.zeros(len(marker_ids), dtype=np.int64)

        for i, (mid, val) in enumerate(zip(marker_ids, expr_values)):

            m_idx = self.id2idx.get(int(mid), 0)

            mn = self.min_vals[m_idx]
            mx = self.max_vals[m_idx]

            scaled = (val - mn) / (mx - mn)

            scaled = max(0.0, min(1.0, scaled))

            b = int(scaled * self.n_bins)

            if b == self.n_bins:
                b = self.n_bins - 1

            bins[i] = b

        return bins

    def __getitem__(self, idx):

        sample = self.samples[idx]

        label = sample["label_id"]
        path = sample["path"]

        ad = anndata.read_h5ad(path)

        marker_names = ad.var["marker_name"].astype(str).tolist()

        marker_ids_all = [self.vocab.get(name, None) for name in marker_names]

        valid_indices = [i for i, m in enumerate(marker_ids_all) if m is not None]
        valid_marker_ids = [marker_ids_all[i] for i in valid_indices]

        n_cells = ad.n_obs
        k = min(self.cells_per_sample, n_cells)

        rng = np.random.RandomState(idx + int(self.rng.randint(0, 1e8)))

        sampled_cells = rng.choice(n_cells, size=k, replace=False)

        cell_marker_ids = []
        cell_bins = []

        for c in sampled_cells:

            if hasattr(ad.X, "toarray"):
                expr = ad.X[c, :].toarray().flatten()
            else:
                expr = np.asarray(ad.X[c, :]).flatten()

            expr = np.arcsinh(expr / self.arcsinh_cofactor)

            vals = [expr[i] for i in valid_indices]

            marker_idx = [self.id2idx.get(int(mid), 0) for mid in valid_marker_ids]

            bins = self._bin_expression(valid_marker_ids, vals)

            cell_marker_ids.append(np.array(marker_idx, dtype=np.int64))
            cell_bins.append(np.array(bins, dtype=np.int64))

        return {
            "cell_marker_ids": cell_marker_ids,
            "cell_bins": cell_bins,
            "label": label,
            "subject": sample.get("subject", None),
            "file_name": sample["file_name"],
        }