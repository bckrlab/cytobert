import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SampleDataset(Dataset):
    """
    Sample-wise dataset:
    - one item = one sample/file
    - returns K cells (bins) from that sample
    - uses sample_split_csv to prevent leakage
    """

    def __init__(
        self,
        parquet_dir: str,
        scaler_dir: str,
        sample_split_csv: str,
        split: str,
        cells_per_sample: int = 512,
        seed: int = 0,
    ):
        assert split in {"train", "val", "test"}, f"split must be train/val/test, got {split}"
        self.parquet_dir = parquet_dir
        self.cells_per_sample = cells_per_sample
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        # Load split file (authoritative)
        df = pd.read_csv(sample_split_csv)
        required = {"file_name", "label", "split"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"sample_split_csv missing columns: {missing}")

        df = df[df["split"] == split].copy()
        if len(df) == 0:
            raise ValueError(f"No samples found for split='{split}' in {sample_split_csv}")

        self.files = df["file_name"].astype(str).tolist()
        self.file_to_label = dict(zip(df["file_name"], df["label"]))

        # Label encoding (must be consistent across splits)
        # Load full CSV again to get full label set
        df_all = pd.read_csv(sample_split_csv)
        self.labels = sorted(df_all["label"].dropna().unique().tolist())
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}

        # Load bin edges for discretization
        self.bin_edges = np.load(os.path.join(scaler_dir, "bin_edges.npy"))
        self.n_bins = self.bin_edges.shape[1] - 1

    def __len__(self):
        return len(self.files)

    def _bin_expr(self, expr_2d: np.ndarray) -> np.ndarray:
        """
        expr_2d: (K, M) float
        returns: (K, M) int bins in [0, n_bins-1]
        """
        K, M = expr_2d.shape
        bins = np.zeros((K, M), dtype=np.int64)
        for m in range(M):
            bins[:, m] = np.digitize(expr_2d[:, m], self.bin_edges[m]) - 1
        return np.clip(bins, 0, self.n_bins - 1)

    def __getitem__(self, idx):
        fname = self.files[idx]
        label_str = self.file_to_label[fname]
        label = self.label_to_id[label_str]

        # Map file_name -> parquet name
        # You used both "0107_PBMC_23.fcs" and "0107_PBMC_23.805010.fcs" styles.
        # We try common conversions:
        candidates = []
        if fname.endswith(".fcs"):
            candidates.append(fname[:-4] + ".parquet")
        candidates.append(fname + ".parquet")  # if fname already without .fcs

        parquet_path = None
        for cand in candidates:
            p = os.path.join(self.parquet_dir, cand)
            if os.path.exists(p):
                parquet_path = p
                break

        if parquet_path is None:
            raise FileNotFoundError(
                f"Could not find parquet for file_name='{fname}'. Tried: {candidates} in {self.parquet_dir}"
            )

        df = pd.read_parquet(parquet_path, columns=["marker_ids", "expr_values"])

        n = len(df)
        k = min(self.cells_per_sample, n)

        # sample K cells (deterministic per index for reproducibility)
        sampled = df.sample(n=k, random_state=(self.seed + idx))

        expr = np.vstack(sampled["expr_values"].values).astype(np.float32)  # (k, M)
        bins = self._bin_expr(expr)  # (k, M)

        marker_ids = np.array(sampled.iloc[0]["marker_ids"], dtype=np.int64)  # (M,)

        return {
            "marker_ids": torch.tensor(marker_ids, dtype=torch.long),      # (M,)
            "bins": torch.tensor(bins, dtype=torch.long),                  # (K,M)
            "label": torch.tensor(label, dtype=torch.long),                # ()
            "file_name": fname,
        }
