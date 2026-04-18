import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class MaskedCellDataset(Dataset):
    """
    ImmuneFM-style masked cell dataset
    """

    def __init__(
        self,
        parquet_files,
        scaler_dir,
        mask_ratio=0.25,
        cell_sampling_ratio=1.0,
        mask_value=-1,
        seed=0,
    ):
        self.parquet_files = parquet_files
        self.mask_ratio = mask_ratio
        self.mask_value = mask_value
        self.rng = np.random.RandomState(seed)

        # -----------------------------
        # Load scaler + bin params
        # -----------------------------
        # Load pre-computed scaler arrays
        # These arrays are ordered according to marker_ids.npy saved during scaler fitting.
        self.min_vals = np.load(os.path.join(scaler_dir, "min_per_marker.npy"))
        self.max_vals = np.load(os.path.join(scaler_dir, "max_per_marker.npy"))
        self.bin_edges = np.load(os.path.join(scaler_dir, "bin_edges.npy"))
        # Load the global marker ID order to build a mapping from marker_id → index
        marker_ids_path = os.path.join(scaler_dir, "marker_ids.npy")
        if os.path.isfile(marker_ids_path):
            self.marker_ids_sorted = np.load(marker_ids_path)
        else:
            # Fallback: assume IDs are contiguous 0..n_markers-1
            self.marker_ids_sorted = np.arange(len(self.min_vals), dtype=np.int64)
        # Build a dictionary mapping each marker_id (from vocab) to the index in
        # scaler arrays.  This allows per-marker scaling and binning for
        # variable-length panels.
        self.id2idx = {int(mid): idx for idx, mid in enumerate(self.marker_ids_sorted)}
        # Number of unique markers corresponds to the length of the scaler arrays.
        self.n_markers = len(self.marker_ids_sorted)
        # Number of bins inferred from bin_edges shape
        self.n_bins = self.bin_edges.shape[1] - 1

        # -----------------------------
        # Load all cells (metadata only)
        # -----------------------------
        self.cells = []
        rng = np.random.RandomState(seed)

        for pf in parquet_files:
            # Read only the marker and expression columns from each parquet
            # file.  These columns contain a list of marker IDs and
            # corresponding expression values per cell.  For variable
            # panels, list lengths may differ between rows.
            try:
                df = pd.read_parquet(pf, columns=["marker", "expressions"])
            except Exception:
                # Fallback to legacy column names if needed
                df = pd.read_parquet(pf, columns=["marker_ids", "expr_values"])
                df.rename(columns={"marker_ids": "marker", "expr_values": "expressions"}, inplace=True)

            if cell_sampling_ratio < 1.0:
                n_cells = len(df)
                n_sample = max(1, int(n_cells * cell_sampling_ratio))
                df = df.sample(n=n_sample, random_state=seed)

            # Convert each row to a dict with marker IDs and expression values
            for _, row in df.iterrows():
                cell = {
                    "marker_ids": row["marker"],
                    "expr_values": row["expressions"],
                }
                self.cells.append(cell)

        print(f"[INFO] Loaded {len(self.cells)} cells")

    def __len__(self):
        return len(self.cells)

    def _bin_expression(self, marker_ids, expr_values):
        """
        Compute binned expression per marker.

        Given lists of marker IDs and their expression values (of equal
        length), return an array of binned indices, where each bin
        corresponds to the position of the expression value within
        the pre-computed bin edges for that marker.

        Parameters
        ----------
        marker_ids : array-like of int
            List of marker IDs for a single cell.
        expr_values : array-like of float
            Expression values corresponding to the marker IDs.

        Returns
        -------
        bins : np.ndarray
            Array of integer bin indices with the same length as
            marker_ids.
        """
        bins = np.zeros(len(marker_ids), dtype=np.int64)
        for idx, (mid, val) in enumerate(zip(marker_ids, expr_values)):
            # Lookup the marker index in the scaler arrays
            m_idx = self.id2idx.get(int(mid))
            if m_idx is None:
                # Unknown marker: assign to zero bin as a fallback
                bins[idx] = 0
                continue
            # Digitize the expression value using the marker-specific bin edges
            edge = self.bin_edges[m_idx]
            bin_id = np.digitize(val, edge) - 1
            # Clip to valid range [0, n_bins-1]
            if bin_id < 0:
                bin_id = 0
            elif bin_id >= self.n_bins:
                bin_id = self.n_bins - 1
            bins[idx] = bin_id
        return bins

    def __getitem__(self, idx):
        cell = self.cells[idx]

        # Extract marker IDs and expression values for this cell
        marker_ids = np.array(cell["marker_ids"], dtype=np.int64)
        expr = np.array(cell["expr_values"], dtype=np.float32)

        # Convert marker IDs to contiguous marker indices used by the
        # model and scaler arrays
        marker_idx = np.array([self.id2idx.get(int(mid), 0) for mid in marker_ids], dtype=np.int64)

        # -----------------------------
        # Bin expression per marker
        # -----------------------------
        target_bins = self._bin_expression(marker_ids, expr)
        input_bins = target_bins.copy()

        # ---------------------------------------------
        # Mask non-zero expression positions (paper-faithful)
        # ---------------------------------------------
        non_zero = np.where(expr > 0)[0]

        if len(non_zero) == 0:
            mask_idx = np.array([], dtype=np.int64)
        else:
            n_mask = max(1, int(len(non_zero) * self.mask_ratio))
            n_mask = min(n_mask, len(non_zero))
            mask_idx = self.rng.choice(non_zero, n_mask, replace=False)

        input_bins[mask_idx] = self.mask_value

        # -----------------------------
        # Build masks for variable-length panels
        # -----------------------------
        # Attention mask: 1 for valid positions, 0 for padding (no padding here)
        attn_mask = np.ones(len(marker_idx), dtype=np.int64)
        # Loss mask: True for masked positions to compute loss
        loss_mask = np.zeros(len(marker_idx), dtype=bool)
        loss_mask[mask_idx] = True

        return {
            "marker_ids": torch.tensor(marker_idx),
            "input_bins": torch.tensor(input_bins),
            "target_bins": torch.tensor(target_bins),
            "attn_mask": torch.tensor(attn_mask),
            "loss_mask": torch.tensor(loss_mask),
        }
