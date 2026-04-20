import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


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
        marker_ids_path = os.path.join(scaler_dir, "marker_ids.npy")

        if os.path.isfile(marker_ids_path):
            self.marker_ids_sorted = np.load(marker_ids_path)
        else:
            self.marker_ids_sorted = np.arange(len(self.min_vals), dtype=np.int64)

        self.id2idx = {int(mid): idx for idx, mid in enumerate(self.marker_ids_sorted)}

        self.n_markers = len(self.marker_ids_sorted)

        # new bin definition
        # ``bin_edges`` is an array of shape (n_markers, n_bins + 1).  The
        # second dimension encodes the bin boundaries.  Compute
        # ``n_bins`` from this shape rather than from the number of
        # rows, which caused an incorrect value when the number of
        # markers differed from the number of bins.
        self.n_bins = self.bin_edges.shape[1] - 1

        # -----------------------------
        # Load all cells (metadata only)
        # -----------------------------
        self.cells = []
        rng = np.random.RandomState(seed)

        for pf in tqdm(parquet_files, desc="Loading parquet files"):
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
            markers = df["marker"].tolist()
            expressions = df["expressions"].tolist()

            self.cells.extend([
                {"marker_ids": m, "expr_values": e}
                for m, e in zip(markers, expressions)
            ])

        print(f"[INFO] Loaded {len(self.cells)} cells")

    def __len__(self):
        return len(self.cells)

    # def _bin_expression(self, marker_ids, expr_values):
    #     """
    #     Bin expression values for a single cell.  This implementation
    #     first performs min‑max scaling on each expression value using
    #     per‑marker min and max arrays, then uses precomputed bin edges
    #     (in the scaled [0,1] domain) to assign a bin index.  Unknown
    #     marker IDs should have been filtered out prior to calling this
    #     function, but a defensive check remains.

    #     Parameters
    #     ----------
    #     marker_ids : list or array of int
    #         Global marker IDs for this cell.
    #     expr_values : list or array of float
    #         Expression values corresponding to the marker IDs.

    #     Returns
    #     -------
    #     bins : np.ndarray
    #         Array of integer bin indices corresponding to each marker.
    #     """
    #     bins = np.zeros(len(marker_ids), dtype=np.int64)

    #     for i, (mid, val) in enumerate(zip(marker_ids, expr_values)):
    #         m_idx = self.id2idx.get(int(mid))

    #         # Skip unknown markers (should already be filtered)
    #         if m_idx is None:
    #             continue

    #         mn = self.min_vals[m_idx]
    #         mx = self.max_vals[m_idx]

    #         # Min‑Max scaling to [0,1]
    #         scaled = (float(val) - mn) / (mx - mn)

    #         # Clip to [0,1] to avoid out‑of‑range values
    #         scaled = max(0.0, min(1.0, scaled))

    #         # Retrieve the bin edges for this marker (already scaled)
    #         edges = self.bin_edges[m_idx]

    #         # Use numpy.digitize to find the bin index.  digitize
    #         # returns the index in [1, n_bins+1], so subtract 1.
    #         b = np.digitize(scaled, edges) - 1

    #         # Clip bin index to valid range [0, n_bins‑1]
    #         if b < 0:
    #             b = 0
    #         elif b >= self.n_bins:
    #             b = self.n_bins - 1

    #         bins[i] = b

    #     return bins
    def _bin_expression(self, marker_ids, expr_values):

        bins = np.zeros(len(marker_ids), dtype=np.int64)

        for i, (mid, val) in enumerate(zip(marker_ids, expr_values)):

            m_idx = self.id2idx.get(int(mid))
            if m_idx is None:
                continue

            mn = self.min_vals[m_idx]
            mx = self.max_vals[m_idx]

            # -----------------------------
            # Robust scaling + stability
            # -----------------------------
            scaled = (float(val) - mn) / (mx - mn + 1e-8)

            # -----------------------------
            # CRITICAL: clipping (handles outliers)
            # -----------------------------
            scaled = np.clip(scaled, 0.0, 1.0)

            edges = self.bin_edges[m_idx]

            # -----------------------------
            # Stable binning
            # -----------------------------
            b = np.searchsorted(edges, scaled, side="right") - 1
            b = np.clip(b, 0, self.n_bins - 1)

            bins[i] = b

        return bins

    def __getitem__(self, idx):
        cell = self.cells[idx]

        # Extract marker IDs and expression values for this cell
        marker_ids_arr = np.array(cell["marker_ids"], dtype=np.int64)
        expr_arr = np.array(cell["expr_values"], dtype=np.float32)

        # ------------------------------------------------------------
        # Filter out unknown markers
        # ------------------------------------------------------------
        # Build a boolean mask indicating which marker IDs are present
        # in ``id2idx``.  Unknown markers are completely removed from
        # the sequence rather than being mapped to a default index.  This
        # avoids corrupting tokenization when an unknown marker shares
        # the same index as a valid marker (e.g. marker ID 0).
        known_mask = np.array([int(mid) in self.id2idx for mid in marker_ids_arr], dtype=bool)

        # If no known markers remain, return an empty tensor for this cell.
        if not np.any(known_mask):
            return {
                "marker_ids": torch.tensor([], dtype=torch.long),
                "input_bins": torch.tensor([], dtype=torch.long),
                "target_bins": torch.tensor([], dtype=torch.long),
                "attn_mask": torch.tensor([], dtype=torch.long),
                "loss_mask": torch.tensor([], dtype=torch.bool),
            }

        marker_ids = marker_ids_arr[known_mask]
        expr = expr_arr[known_mask]

        # Convert marker IDs to contiguous marker indices used by the
        # model and scaler arrays
        marker_idx = np.array([self.id2idx[int(mid)] for mid in marker_ids], dtype=np.int64)

        # -----------------------------
        # Bin expression per marker
        # -----------------------------
        target_bins = self._bin_expression(marker_ids, expr)
        input_bins = target_bins.copy()

        # ---------------------------------------------
        # Mask non‑zero expression positions.  Only markers with
        # expression values strictly greater than zero are eligible to be
        # masked.  This prevents zero entries (e.g. dropped markers or
        # missing values) from being masked, which would provide no
        # training signal.
        # ---------------------------------------------
        non_zero = np.where(expr > 0.0)[0]

        if len(non_zero) == 0:
            mask_idx = np.array([], dtype=np.int64)
        else:
            n_mask = max(1, int(len(non_zero) * self.mask_ratio))
            n_mask = min(n_mask, len(non_zero))
            mask_idx = self.rng.choice(non_zero, n_mask, replace=False)

        input_bins[mask_idx] = self.mask_value

        # -----------------------------
        # Build masks for variable‑length panels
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
