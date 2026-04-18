import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SampleDataset(Dataset):
    """
    Sample‑wise classification dataset for variable‑length panels.

    Each sample corresponds to a single FCS/Parquet file containing many
    single‑cell measurements.  A fixed number of cells are randomly
    selected from the file (``cells_per_sample``), their marker IDs are
    mapped to contiguous indices, and their expression values are binned
    using per‑marker bin edges loaded from ``scaler_dir``.  The result
    for a sample is a list of variable‑length sequences—one per cell.

    Attributes
    ----------
    samples : list of dict
        Each entry contains ``file_name``, ``subject``, ``label_id``, and
        the full path to the Parquet file.  This list defines the order
        of the dataset.
    labels : list of str
        Sorted list of unique label names.
    label_to_id : dict
        Mapping from label name to integer class index.
    id2idx : dict
        Mapping from global marker ID (from vocabulary) to index into
        scaler arrays.  Unknown marker IDs default to index 0.
    n_bins : int
        Number of expression bins (per marker).
    """

    def __init__(
        self,
        parquet_dir: str,
        scaler_dir: str,
        label_csv: str,
        cells_per_sample: int = 512,
        n_subsamples: int = 1,
        seed: int = 0,
    ):
        self.parquet_dir = parquet_dir
        self.cells_per_sample = cells_per_sample
        self.n_subsamples = max(1, n_subsamples)
        self.rng = np.random.RandomState(seed)

        # ------------------------------------------------------------
        # Load label file
        # Expect columns: subject, file_name, label or labels
        # ------------------------------------------------------------
        label_df = pd.read_csv(label_csv)
        # Determine the label column name (label vs labels)
        if "label" in label_df.columns:
            label_col = "label"
        elif "labels" in label_df.columns:
            label_col = "labels"
        else:
            raise ValueError("label_csv must contain a 'label' or 'labels' column")

        self.labels = sorted(label_df[label_col].unique().tolist())
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}

        # Build list of base samples with file paths, subjects, and label IDs
        base_samples = []
        for _, row in label_df.iterrows():
            file_name = row["file_name"]
            subject = row.get("subject", None)
            label_name = row[label_col]
            label_id = self.label_to_id[label_name]

            # Derive the actual Parquet file path.  The label file may
            # reference files by .fcs or .parquet name; we try a few
            # candidate names until one exists.
            candidates = []
            base_name = os.path.splitext(file_name)[0]  # remove extension
            # Candidate with .datatable.parquet suffix
            candidates.append(f"{base_name}.datatable.parquet")
            # Candidate with .parquet suffix
            candidates.append(f"{base_name}.parquet")
            # Candidate with .fcs replaced by .datatable.parquet
            if file_name.lower().endswith(".fcs"):
                candidates.append(file_name[:-4] + ".datatable.parquet")

            found_path = None
            for cand in candidates:
                cand_path = os.path.join(self.parquet_dir, cand)
                if os.path.isfile(cand_path):
                    found_path = cand_path
                    break
            if found_path is None:
                raise FileNotFoundError(
                    f"Could not find a Parquet file for '{file_name}' in {self.parquet_dir}. "
                    f"Tried candidates: {candidates}"
                )

            base_samples.append({
                "file_name": file_name,
                "subject": subject,
                "label_id": label_id,
                "path": found_path,
            })

        # Optionally replicate each base sample n_subsamples times to allow
        # multiple random subsamplings from the same file.  Each replicate
        # receives a unique subsample_id.  Downstream, the index of the
        # sample is used as the random seed for sampling cells.
        self.samples = []
        for base in base_samples:
            for j in range(self.n_subsamples):
                sample_copy = base.copy()
                sample_copy["subsample_id"] = j
                self.samples.append(sample_copy)

        # ------------------------------------------------------------
        # Load scaler arrays and build marker mapping
        # ------------------------------------------------------------
        # Per‑marker min/max/bin edges
        min_vals_path = os.path.join(scaler_dir, "min_per_marker.npy")
        max_vals_path = os.path.join(scaler_dir, "max_per_marker.npy")
        bin_edges_path = os.path.join(scaler_dir, "bin_edges.npy")
        marker_ids_path = os.path.join(scaler_dir, "marker_ids.npy")

        self.min_vals = np.load(min_vals_path)
        self.max_vals = np.load(max_vals_path)
        self.bin_edges = np.load(bin_edges_path)
        self.n_bins = self.bin_edges.shape[1] - 1

        if os.path.isfile(marker_ids_path):
            marker_ids_sorted = np.load(marker_ids_path)
        else:
            marker_ids_sorted = np.arange(len(self.min_vals), dtype=np.int64)

        # Build dictionary mapping global marker ID (from vocabulary) to index
        # into scaler arrays.  Unknown marker IDs will default to index 0.
        self.id2idx = {int(mid): idx for idx, mid in enumerate(marker_ids_sorted)}

    def __len__(self):
        return len(self.samples)

    def _bin_expression(self, marker_ids, expr_values):
        """
        Bin expression values for a single cell.

        Parameters
        ----------
        marker_ids : list or array of int
            Global marker IDs for this cell.
        expr_values : list or array of float
            Expression values corresponding to the marker IDs.

        Returns
        -------
        bins : np.ndarray
            Array of integer bin indices corresponding to each marker.
        """
        bins = np.zeros(len(marker_ids), dtype=np.int64)
        for i, (mid, val) in enumerate(zip(marker_ids, expr_values)):
            m_idx = self.id2idx.get(int(mid), 0)
            edges = self.bin_edges[m_idx]
            # Determine bin index (digitize returns index in [1, n_bins+1])
            b = np.digitize(val, edges) - 1
            if b < 0:
                b = 0
            elif b >= self.n_bins:
                b = self.n_bins - 1
            bins[i] = b
        return bins

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label = sample["label_id"]
        # Read the Parquet file for this sample
        df = pd.read_parquet(sample["path"], columns=["marker", "expressions"])
        n_cells = len(df)
        # Sample a subset of cells if necessary
        k = min(self.cells_per_sample, n_cells)
        sampled_df = df.sample(n=k, random_state=idx)

        cell_marker_ids = []
        cell_bins = []
        # For each selected cell, compute marker indices and binned expressions
        for _, row in sampled_df.iterrows():
            marker_ids = row["marker"]
            expr_values = row["expressions"]
            # Convert marker IDs to contiguous indices using id2idx
            # Convert marker IDs to contiguous indices using id2idx
            marker_idx = [self.id2idx.get(int(mid), 0) for mid in marker_ids]
            # Bin expression values
            binned = self._bin_expression(marker_ids, expr_values)
            # Ensure one‑dimensional numpy arrays (flatten in case nested lists
            # produce extra dimensions)
            cell_marker_ids.append(np.array(marker_idx, dtype=np.int64).reshape(-1))
            cell_bins.append(binned.reshape(-1))

        return {
            "cell_marker_ids": cell_marker_ids,
            "cell_bins": cell_bins,
            "label": label,
            "subject": sample.get("subject", None),
            "file_name": sample["file_name"],
        }