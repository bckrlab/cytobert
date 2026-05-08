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
        arcsinh_cofactor: float = 5.0,
        sample_ratio: float = 0.01,
        seed: int = 0,
        pretrain_run_dir: str = None,
        scaler_name: str = None,
        n_bins: int = 64,
    ):
        import anndata

        self.data_dir = data_dir
        self.cells_per_sample = cells_per_sample
        self.n_subsamples = max(1, n_subsamples)
        self.arcsinh_cofactor = arcsinh_cofactor
        self.sample_ratio = sample_ratio
        self.seed = seed

        # -----------------------------
        # Load vocab
        # -----------------------------
        with open(vocab_json) as f:
            vocab = json.load(f)
        self.vocab = {str(k): int(v) for k, v in vocab.items()}

        # -----------------------------
        # Load labels
        # -----------------------------
        df = pd.read_csv(label_csv)

        label_col = "label" if "label" in df.columns else "labels"
        self.labels = sorted(df[label_col].unique())
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}

        base_samples = []

        for _, row in df.iterrows():

            fname = row["file_name"]
            label_id = self.label_to_id[row[label_col]]

            base = os.path.splitext(fname)[0]

            candidates = [
                fname if fname.endswith(".h5ad") else None,
                f"{base}.h5ad"
            ]

            path = None
            for c in candidates:
                if c is None:
                    continue
                p = os.path.join(data_dir, c)
                if os.path.isfile(p):
                    path = p
                    break

            if path is None:
                raise FileNotFoundError(fname)

            base_samples.append({
                "path": path,
                "label_id": label_id,
                "subject": row.get("subject"),
                "file_name": fname
            })

        self.samples = []
        for s in base_samples:
            for j in range(self.n_subsamples):
                x = s.copy()
                x["subsample_id"] = j
                self.samples.append(x)

        # ============================================================
        # 🔥 SCALER LOGIC (DUAL MODE)
        # ============================================================

        if pretrain_run_dir is not None:
            # =========================
            # ✅ USE PRETRAIN SCALER
            # =========================
            if scaler_name is None:
                raise ValueError("scaler_name required with pretrain_run_dir")

            scaler_path = os.path.join(pretrain_run_dir, scaler_name)

            self.min_vals = np.load(os.path.join(scaler_path, "min_per_marker.npy"))
            self.max_vals = np.load(os.path.join(scaler_path, "max_per_marker.npy"))
            self.bin_edges = np.load(os.path.join(scaler_path, "bin_edges.npy"))

            marker_ids = np.load(os.path.join(scaler_path, "marker_ids.npy"))
            self.id2idx = {int(mid): i for i, mid in enumerate(marker_ids)}

            self.n_bins = self.bin_edges.shape[1] - 1

            print(f"[INFO] Using PRETRAIN scaler: {scaler_name}")

        else:
            # =========================
            # ⚠️ RECOMPUTE SCALER
            # =========================
            print("[WARN] Recomputing scaler from finetuning data")

            marker_values = defaultdict(list)
            rng = np.random.RandomState(seed)

            for s in base_samples:

                ad = anndata.read_h5ad(s["path"])
                marker_names = ad.var["marker_name"].astype(str).tolist()
                mids = [self.vocab.get(m) for m in marker_names]

                n_cells = ad.n_obs
                n_sample = max(1, int(n_cells * self.sample_ratio))

                idxs = rng.choice(n_cells, n_sample, replace=False)

                for i in idxs:

                    if hasattr(ad.X, "toarray"):
                        expr = ad.X[i, :].toarray().flatten()
                    else:
                        expr = np.asarray(ad.X[i, :]).flatten()

                    expr = np.arcsinh(expr / self.arcsinh_cofactor)

                    for j, mid in enumerate(mids):
                        if mid is None:
                            continue
                        marker_values[mid].append(float(expr[j]))

            marker_ids = sorted(marker_values.keys())
            self.id2idx = {mid: i for i, mid in enumerate(marker_ids)}

            self.n_bins = n_bins
            EPS = 1e-6

            self.min_vals = np.zeros(len(marker_ids))
            self.max_vals = np.zeros(len(marker_ids))
            self.bin_edges = np.zeros((len(marker_ids), n_bins + 1))

            for i, mid in enumerate(marker_ids):

                vals = np.asarray(marker_values[mid])

                mn, mx = vals.min(), vals.max()
                if mx - mn < EPS:
                    mx = mn + EPS

                self.min_vals[i] = mn
                self.max_vals[i] = mx

                self.bin_edges[i] = np.linspace(0.0, 1.0, n_bins + 1)

    # ============================================================
    # 🔥 CONSISTENT BINNING (USED IN BOTH MODES)
    # ============================================================
    def _bin_expression(self, marker_ids, expr_values):

        bins = np.zeros(len(marker_ids), dtype=np.int64)

        for i, (mid, val) in enumerate(zip(marker_ids, expr_values)):

            m_idx = self.id2idx.get(int(mid))
            if m_idx is None:
                continue

            mn = self.min_vals[m_idx]
            mx = self.max_vals[m_idx]

            scaled = (val - mn) / (mx - mn + 1e-6)
            scaled = np.clip(scaled, 0.0, 1.0)

            edges = self.bin_edges[m_idx]

            b = np.searchsorted(edges, scaled, side="right") - 1
            b = np.clip(b, 0, self.n_bins - 1)

            bins[i] = b

        return bins

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        import anndata

        s = self.samples[idx]

        ad = anndata.read_h5ad(s["path"])

        names = ad.var["marker_name"].astype(str).tolist()
        mids_all = [self.vocab.get(n) for n in names]

        valid = [i for i, m in enumerate(mids_all) if m is not None]
        mids = [mids_all[i] for i in valid]

        n_cells = ad.n_obs
        k = min(self.cells_per_sample, n_cells)

        sampling_seed = s.get("sampling_seed", self.seed + idx * 131)
        rng = np.random.RandomState(sampling_seed)

        chosen = rng.choice(n_cells, k, replace=False)

        cell_marker_ids, cell_bins = [], []

        for c in chosen:

            if hasattr(ad.X, "toarray"):
                expr = ad.X[c, :].toarray().flatten()
            else:
                expr = np.asarray(ad.X[c, :]).flatten()

            expr = np.arcsinh(expr / self.arcsinh_cofactor)
            vals = [expr[i] for i in valid]

            mids_f, vals_f = [], []

            for m, v in zip(mids, vals):
                if m in self.id2idx:
                    mids_f.append(m)
                    vals_f.append(v)

            if not mids_f:
                continue

            marker_idx = np.array(
                [self.id2idx[m] for m in mids_f],
                dtype=np.int64
            )

            bins = self._bin_expression(mids_f, vals_f)

            cell_marker_ids.append(marker_idx)
            cell_bins.append(bins)

        return {
            "cell_marker_ids": cell_marker_ids,
            "cell_bins": cell_bins,
            "label": s["label_id"],
            "subject": s.get("subject"),
            "file_name": s["file_name"],
        }
    
class ContinuousSampleDatasetH5AD(Dataset):
    """
    Dataset for continuous baseline models.

    Each sample corresponds to one .h5ad file.
    Expression values are:
    1. arcsinh-transformed
    2. min-max scaled per marker
    3. restricted to markers common across all files and present in vocab.json
    """

    def __init__(
        self,
        data_dir: str,
        vocab_json: str,
        label_csv: str,
        cells_per_sample: int = 512,
        n_subsamples: int = 1,
        arcsinh_cofactor: float = 5.0,
        sample_ratio: float = 0.01,
        seed: int = 0,
    ) -> None:

        if anndata is None:
            raise ImportError("anndata is required but not installed.")

        self.data_dir = data_dir
        self.cells_per_sample = cells_per_sample
        self.n_subsamples = max(1, n_subsamples)
        self.arcsinh_cofactor = arcsinh_cofactor
        self.sample_ratio = sample_ratio
        self.rng = np.random.RandomState(seed)

        with open(vocab_json, "r") as f:
            vocab = json.load(f)

        self.vocab = {str(k): int(v) for k, v in vocab.items()}

        label_df = pd.read_csv(label_csv)

        if "label" in label_df.columns:
            label_col = "label"
        elif "labels" in label_df.columns:
            label_col = "labels"
        else:
            raise ValueError("label_csv must contain a 'label' or 'labels' column")

        self.labels = sorted(label_df[label_col].unique().tolist())
        self.label_to_id = {label: i for i, label in enumerate(self.labels)}

        base_samples = []

        for _, row in label_df.iterrows():
            file_name = row["file_name"]
            subject = row.get("subject", None)
            label_name = row[label_col]
            label_id = self.label_to_id[label_name]

            base_name = os.path.splitext(file_name)[0]
            candidates = []

            if file_name.lower().endswith(".h5ad"):
                candidates.append(file_name)

            candidates.append(f"{base_name}.h5ad")

            found_path = None

            for cand in candidates:
                cand_path = os.path.join(self.data_dir, cand)
                if os.path.isfile(cand_path):
                    found_path = cand_path
                    break

            if found_path is None:
                raise FileNotFoundError(
                    f"Could not find .h5ad file for '{file_name}' in {self.data_dir}"
                )

            base_samples.append(
                {
                    "file_name": file_name,
                    "subject": subject,
                    "label_id": label_id,
                    "path": found_path,
                }
            )

        marker_sets = []

        for sample in base_samples:
            ad = anndata.read_h5ad(sample["path"])

            if "marker_name" not in ad.var:
                raise ValueError(
                    f"{sample['path']} does not contain 'marker_name' in adata.var"
                )

            marker_sets.append(set(ad.var["marker_name"].astype(str).tolist()))

        common_marker_names = set.intersection(*marker_sets)

        self.common_markers = sorted(
            [m for m in common_marker_names if m in self.vocab]
        )

        if len(self.common_markers) == 0:
            raise ValueError("No common markers found after intersecting with vocab.json.")

        self.common_marker_to_idx = {
            marker: i for i, marker in enumerate(self.common_markers)
        }

        self.n_markers = len(self.common_markers)

        print(f"[INFO] Continuous common markers: {self.n_markers}")

        self.samples = []

        for base in base_samples:
            for j in range(self.n_subsamples):
                sample_copy = base.copy()
                sample_copy["subsample_id"] = j
                self.samples.append(sample_copy)

        self.min_vals = np.full(self.n_markers, np.inf, dtype=np.float32)
        self.max_vals = np.full(self.n_markers, -np.inf, dtype=np.float32)

        marker_values = {i: [] for i in range(self.n_markers)}

        for sample in base_samples:
            ad = anndata.read_h5ad(sample["path"])
            marker_names = ad.var["marker_name"].astype(str).tolist()

            file_marker_positions = []

            for m_idx, name in enumerate(marker_names):
                if name in self.common_marker_to_idx:
                    file_marker_positions.append(
                        (m_idx, self.common_marker_to_idx[name])
                    )

            n_cells = ad.n_obs
            n_sample = max(1, int(n_cells * self.sample_ratio))
            n_sample = min(n_sample, n_cells)

            cell_indices = self.rng.choice(n_cells, size=n_sample, replace=False)

            for idx in cell_indices:
                if hasattr(ad.X, "toarray"):
                    expr = ad.X[idx, :].toarray().flatten()
                else:
                    expr = np.asarray(ad.X[idx, :]).flatten()

                expr = np.arcsinh(expr / self.arcsinh_cofactor)

                for local_idx, common_idx in file_marker_positions:
                    marker_values[common_idx].append(float(expr[local_idx]))

        for marker_idx, values in marker_values.items():
            if len(values) == 0:
                self.min_vals[marker_idx] = 0.0
                self.max_vals[marker_idx] = 0.0
            else:
                self.min_vals[marker_idx] = np.min(values)
                self.max_vals[marker_idx] = np.max(values)

        self.min_vals[np.isinf(self.min_vals)] = 0.0
        self.max_vals[np.isinf(self.max_vals)] = 0.0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        ad = anndata.read_h5ad(sample["path"])

        marker_names = ad.var["marker_name"].astype(str).tolist()

        file_marker_positions = []

        for m_idx, name in enumerate(marker_names):
            if name in self.common_marker_to_idx:
                file_marker_positions.append((m_idx, self.common_marker_to_idx[name]))

        n_cells = ad.n_obs
        k = min(self.cells_per_sample, n_cells)

        sampling_seed = sample.get("sampling_seed", idx)
        rng = np.random.RandomState(sampling_seed)
        replace = k > n_cells
        cell_indices = rng.choice(n_cells, size=k, replace=replace)

        features = np.zeros((k, self.n_markers), dtype=np.float32)

        for i, cell_idx in enumerate(cell_indices):
            if hasattr(ad.X, "toarray"):
                expr = ad.X[cell_idx, :].toarray().flatten()
            else:
                expr = np.asarray(ad.X[cell_idx, :]).flatten()

            expr = np.arcsinh(expr / self.arcsinh_cofactor)

            for local_idx, common_idx in file_marker_positions:
                min_val = self.min_vals[common_idx]
                max_val = self.max_vals[common_idx]

                if max_val > min_val:
                    scaled = (expr[local_idx] - min_val) / (max_val - min_val)
                    scaled = max(0.0, min(1.0, scaled))
                    features[i, common_idx] = scaled

        return {
            "features": features,
            "label": sample["label_id"],
            "subject": sample["subject"],
        }