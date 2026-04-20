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
        """
        Initialize a SampleDataset for Parquet data.

        Parameters
        ----------
        parquet_dir : str
            Directory containing .parquet files (one per sample).
        scaler_dir : str
            Directory containing per‑marker min/max and bin edge arrays saved
            during pretraining.  These arrays are used to discretise
            expression values.
        label_csv : str
            CSV file mapping each sample to a subject and class label.  Must
            contain at least the columns ``file_name`` and either ``label``
            or ``labels``.  The optional ``subject`` column is used for
            grouped cross‑validation.
        cells_per_sample : int, optional
            Number of single‑cell measurements to randomly sample from each
            file.  Default is 512.
        n_subsamples : int, optional
            Number of independent subsamples to draw from each file.  Each
            subsample is treated as a separate dataset entry.  Default is 1.
        seed : int, optional
            Random seed controlling the reproducibility of cell sampling.
            Default is 0.
        """
        self.parquet_dir = parquet_dir
        self.cells_per_sample = cells_per_sample
        self.n_subsamples = max(1, n_subsamples)
        # Store the base seed so that each sample uses a deterministic
        # random seed derived from its index and subsample_id.  This
        # ensures reproducible cell sampling regardless of DataLoader
        # ordering, number of workers, or shuffling.  A local RandomState
        # will be created in ``__getitem__`` for each sample.
        self.seed = seed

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
        # into scaler arrays.  Only markers present in the scaler arrays are
        # included.  Unknown marker IDs are intentionally omitted so they
        # can be skipped during data loading rather than mapped to 0.
        self.id2idx = {int(mid): idx for idx, mid in enumerate(marker_ids_sorted)}

    def __len__(self):
        return len(self.samples)

    def _bin_expression(self, marker_ids, expr_values):
        """
        Discretise expression values for a single cell into integer bin indices.

        Only marker IDs present in ``self.id2idx`` are considered.  Marker IDs
        not present in the mapping are skipped entirely rather than being
        mapped to a default bin.  This avoids inadvertently assigning
        expression values to the wrong marker when the vocabulary is missing
        entries.

        Parameters
        ----------
        marker_ids : iterable of int
            Global marker identifiers for a single cell.
        expr_values : iterable of float
            Expression values (already arcsinh‑transformed if required) for
            each marker in ``marker_ids``.

        Returns
        -------
        bins : np.ndarray
            One‑dimensional array of integer bin indices corresponding to
            markers found in ``self.id2idx``.  Unknown markers are omitted
            entirely from the result.
        """
        bins = []
        for mid, val in zip(marker_ids, expr_values):
            # Skip markers that are not present in the scaler mapping
            idx = self.id2idx.get(int(mid))
            if idx is None:
                continue
            edges = self.bin_edges[idx]
            # Determine the bin index; np.digitize returns indices in
            # [1, n_bins+1], so subtract one to get [0, n_bins].  Clamp
            # values that fall outside the range to ensure a valid bin.
            b = int(np.digitize(val, edges) - 1)
            if b < 0:
                b = 0
            elif b >= self.n_bins:
                b = self.n_bins - 1
            bins.append(b)
        return np.asarray(bins, dtype=np.int64)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label = sample["label_id"]
        # Read the Parquet file for this sample
        df = pd.read_parquet(sample["path"], columns=["marker", "expressions"])
        n_cells = len(df)
        # Determine number of cells to sample
        k = min(self.cells_per_sample, n_cells)
        # Use a deterministic per‑sample seed to generate cell indices.  This
        # seed incorporates the dataset index and subsample_id so that
        # repeated accesses of the same dataset entry (e.g., due to
        # oversampling) draw the same subset of cells.  Shuffling or
        # ordering of the DataLoader does not affect this seed.
        sample_seed = int(self.seed + sample.get("subsample_id", 0) + idx * 131)
        rng = np.random.RandomState(sample_seed)
        if n_cells > 0:
            sampled_indices = rng.choice(n_cells, size=k, replace=False)
            sampled_df = df.iloc[sampled_indices]
        else:
            sampled_df = df

        cell_marker_ids = []
        cell_bins = []
        # For each selected cell, compute marker indices and binned expressions
        for _, row in sampled_df.iterrows():
            marker_ids = row["marker"]
            expr_values = row["expressions"]
            # Filter out marker IDs that are not present in id2idx mapping
            valid_mids = []
            valid_vals = []
            for mid, val in zip(marker_ids, expr_values):
                if int(mid) in self.id2idx:
                    valid_mids.append(int(mid))
                    valid_vals.append(val)
            # If no valid markers remain, skip this cell
            if not valid_mids:
                continue
            # Convert marker IDs to contiguous indices
            marker_idx = [self.id2idx[int(mid)] for mid in valid_mids]
            # Bin expression values using valid marker IDs and values
            binned = self._bin_expression(valid_mids, valid_vals)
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


class SampleDatasetH5AD(Dataset):
    """
    Sample‑wise classification dataset for .h5ad files with arcsinh scaling and
    dynamic binning.

    This dataset expects a directory of AnnData (.h5ad) files and a label CSV
    mapping those files to subject IDs and class labels.  Marker names are
    mapped to integer IDs via a provided vocabulary JSON.  Expression values
    are transformed using an arcsinh function and discretised into bins
    computed from the dataset itself.  Unknown markers (not found in the
    vocabulary) are ignored during expression binning.

    Parameters
    ----------
    data_dir : str
        Directory containing .h5ad files for fine‑tuning.
    vocab_json : str
        Path to a JSON file mapping marker names to integer IDs.  This
        vocabulary must be compatible with the pre‑trained ImmuneFM model.
    label_csv : str
        CSV file with columns ``subject``, ``file_name``, and a label
        column (``label`` or ``labels``).  ``file_name`` entries must
        correspond exactly to the .h5ad filenames in ``data_dir``.
    cells_per_sample : int, optional
        Number of cells to randomly sample from each file for training.
        Default is 512.
    n_subsamples : int, optional
        Number of independent subsamples to draw from each file (useful
        for data augmentation).  Default is 1.
    n_bins : int, optional
        Number of bins to discretise expression values.  Must match the
        number of bins expected by the pre‑trained ImmuneFM model.  If
        ``pretrain_run_dir`` is provided, this parameter will be ignored
        and derived from the pre‑training scaler instead.  Default is 64.
    arcsinh_cofactor : float, optional
        Cofactor used in the arcsinh transformation: ``arcsinh(x / cofactor)``.
        Default is 5.0.
    sample_ratio : float, optional
        Fraction of cells to sample from each file when computing per‑marker
        min/max for binning.  Reducing this ratio speeds up scaler
        computation on large datasets.  Default is 0.01 (1%).
    seed : int, optional
        Random seed for reproducible cell sampling.  Default is 0.
    """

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
        scaler_dir: Union[str, None] = None,
    ):
        """
        Initialize a SampleDataset for H5AD files.

        Parameters
        ----------
        data_dir : str
            Directory containing .h5ad files.
        vocab_json : str
            Path to a JSON file mapping marker names to integer IDs.
        label_csv : str
            CSV file mapping files to subjects and class labels.  Must contain
            columns ``file_name`` and either ``label`` or ``labels``.  An
            optional ``subject`` column specifies subject IDs; if absent,
            ``file_name`` is used as the subject identifier.
        cells_per_sample : int, optional
            Number of cells to sample from each file.  Default 512.
        n_subsamples : int, optional
            Number of independent subsamples to draw from each file.  Default 1.
        n_bins : int, optional
            Number of bins to discretise expression values when ``scaler_dir`` is
            not provided.  Default 64.
        arcsinh_cofactor : float, optional
            Cofactor for arcsinh transformation.  Default 5.0.
        sample_ratio : float, optional
            Fraction of cells to sample per file when computing min/max and
            bin edges if ``scaler_dir`` is not provided.  Default 0.01.
        seed : int, optional
            Base random seed for reproducible subsampling.  Default 0.
        scaler_dir : str or None, optional
            Path to a directory containing precomputed ``min_per_marker.npy``,
            ``max_per_marker.npy``, ``bin_edges.npy`` and optionally
            ``marker_ids.npy``.  When provided, these arrays are loaded to
            determine per‑marker scaling instead of computing them from
            scratch.  The number of bins is inferred from ``bin_edges.npy``.
        """
        if anndata is None:
            raise ImportError(
                "anndata is required to use SampleDatasetH5AD but is not installed."
            )

        self.data_dir = data_dir
        self.cells_per_sample = cells_per_sample
        self.n_subsamples = max(1, n_subsamples)
        self.arcsinh_cofactor = arcsinh_cofactor
        self.sample_ratio = sample_ratio
        self.seed = seed

        # Load vocabulary mapping marker names to integer IDs
        with open(vocab_json, "r") as f:
            vocab = json.load(f)
        self.vocab = {str(k): int(v) for k, v in vocab.items()}

        # ------------------------------------------------------------
        # Load label file
        # ------------------------------------------------------------
        label_df = pd.read_csv(label_csv)
        if "label" in label_df.columns:
            label_col = "label"
        elif "labels" in label_df.columns:
            label_col = "labels"
        else:
            raise ValueError("label_csv must contain a 'label' or 'labels' column")
        self.labels = sorted(label_df[label_col].unique().tolist())
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}

        # Build list of base samples (file paths, subjects, label IDs)
        base_samples = []
        for _, row in label_df.iterrows():
            file_name = row["file_name"]
            subject = row.get("subject", None)
            label_name = row[label_col]
            label_id = self.label_to_id[label_name]
            base_name = os.path.splitext(file_name)[0]
            # Candidate names: original name (if .h5ad extension) and with .h5ad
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
                    f"Could not find an h5ad file for '{file_name}' in {self.data_dir}. "
                    f"Tried candidates: {', '.join(candidates)}"
                )
            base_samples.append(
                {
                    "file_name": file_name,
                    "subject": subject,
                    "label_id": label_id,
                    "path": found_path,
                }
            )

        # Replicate each base sample ``n_subsamples`` times
        self.samples = []
        for base in base_samples:
            for j in range(self.n_subsamples):
                copy = base.copy()
                copy["subsample_id"] = j
                self.samples.append(copy)

        # ------------------------------------------------------------
        # Load or compute per‑marker scaling arrays
        # ------------------------------------------------------------
        # When scaler_dir is provided, load precomputed min/max/bin_edges and
        # optional marker_ids to build id2idx mapping.  Otherwise compute
        # scaling from the dataset itself.
        if scaler_dir is not None:
            # Paths to precomputed arrays
            min_path = os.path.join(scaler_dir, "min_per_marker.npy")
            max_path = os.path.join(scaler_dir, "max_per_marker.npy")
            edges_path = os.path.join(scaler_dir, "bin_edges.npy")
            if not (os.path.isfile(min_path) and os.path.isfile(max_path) and os.path.isfile(edges_path)):
                raise FileNotFoundError(
                    f"Expected min_per_marker.npy, max_per_marker.npy and bin_edges.npy in {scaler_dir}."
                )
            min_vals = np.load(min_path)
            max_vals = np.load(max_path)
            bin_edges = np.load(edges_path)
            # Determine number of bins from shape of bin_edges
            self.n_bins = int(bin_edges.shape[1] - 1)
            # Optionally load marker IDs; if missing, assume sequential IDs
            marker_ids_path = os.path.join(scaler_dir, "marker_ids.npy")
            if os.path.isfile(marker_ids_path):
                marker_ids_sorted = np.load(marker_ids_path)
            else:
                # When marker_ids are not provided, assume markers correspond
                # to indices in min_vals/max_vals/bin_edges
                marker_ids_sorted = np.arange(len(min_vals), dtype=np.int64)
            # Save arrays
            self.min_vals = min_vals.astype(np.float32)
            self.max_vals = max_vals.astype(np.float32)
            self.bin_edges = bin_edges.astype(np.float32)
            # Build mapping from marker ID to index
            self.id2idx = {int(mid): idx for idx, mid in enumerate(marker_ids_sorted)}
        else:
            # Use provided n_bins to discretise expression values
            self.n_bins = int(n_bins)
            # Collect per‑marker expression values for min/max estimation
            marker_values: dict[int, list] = defaultdict(list)
            # Use a local RNG for scaling computation
            rng = np.random.RandomState(seed)
            for sample in base_samples:
                file_path = sample["path"]
                ad = anndata.read_h5ad(file_path)
                if "marker_name" not in ad.var:
                    raise ValueError(
                        f"AnnData file {file_path} does not contain 'marker_name' in adata.var"
                    )
                marker_names = ad.var["marker_name"].astype(str).tolist()
                marker_ids_all = [self.vocab.get(name, None) for name in marker_names]
                # Determine number of cells to sample for scaling
                n_cells = ad.n_obs
                n_sample = max(1, int(n_cells * self.sample_ratio))
                # Sample cells for min/max computation
                cell_indices = rng.choice(n_cells, size=n_sample, replace=False)
                for idx in cell_indices:
                    if hasattr(ad.X, "toarray"):
                        expr_row = ad.X[idx, :].toarray().flatten()
                    else:
                        expr_row = np.asarray(ad.X[idx, :]).flatten()
                    expr_row = np.arcsinh(expr_row / self.arcsinh_cofactor)
                    # Accumulate values per known marker ID
                    for m_idx, mid in enumerate(marker_ids_all):
                        if mid is None:
                            continue
                        marker_values[mid].append(float(expr_row[m_idx]))
            # Sort marker IDs
            marker_ids_sorted = sorted(marker_values.keys())
            # Initialise arrays
            min_vals = np.zeros(len(marker_ids_sorted), dtype=np.float32)
            max_vals = np.zeros(len(marker_ids_sorted), dtype=np.float32)
            bin_edges = np.zeros((len(marker_ids_sorted), self.n_bins + 1), dtype=np.float32)
            EPS = 1e-6
            for i, mid in enumerate(marker_ids_sorted):
                vals = np.asarray(marker_values[mid], dtype=np.float32)
                if vals.size == 0:
                    mn, mx = 0.0, 1.0
                else:
                    mn, mx = float(vals.min()), float(vals.max())
                    if mx - mn < EPS:
                        mx = mn + EPS
                min_vals[i] = mn
                max_vals[i] = mx
                bin_edges[i] = np.linspace(mn, mx, self.n_bins + 1, dtype=np.float32)
            self.min_vals = min_vals
            self.max_vals = max_vals
            self.bin_edges = bin_edges
            # Build id2idx mapping for known markers
            self.id2idx = {int(mid): idx for idx, mid in enumerate(marker_ids_sorted)}

    def __len__(self) -> int:
        return len(self.samples)

    def _bin_expression(self, marker_ids: list, expr_values: list) -> np.ndarray:
        """
        Bin expression values for a single cell using per‑marker bin edges.

        Only markers present in ``self.id2idx`` are considered.  Unknown marker IDs
        are ignored to avoid mapping them to a default index.

        Parameters
        ----------
        marker_ids : list of int
            Vocabulary marker IDs for this cell.
        expr_values : list or array of float
            Arcsinh‑transformed expression values corresponding to the marker IDs.

        Returns
        -------
        bins : np.ndarray
            Array of integer bin indices corresponding to each marker.  Its length
            equals the number of marker IDs provided.  Unknown markers are
            skipped, so their bins are omitted.
        """
        bin_list = []
        for mid, val in zip(marker_ids, expr_values):
            m_idx = self.id2idx.get(int(mid))
            if m_idx is None:
                # Skip unknown marker IDs entirely
                continue
            edges = self.bin_edges[m_idx]
            # np.digitize returns index in [1, n_bins+1]
            b = np.digitize(val, edges) - 1
            if b < 0:
                b = 0
            elif b >= self.n_bins:
                b = self.n_bins - 1
            bin_list.append(b)
        return np.asarray(bin_list, dtype=np.int64)

    def __getitem__(self, idx: int) -> dict:
        """
        Return a dictionary containing per‑cell marker indices, binned expressions,
        and metadata for a single sample.  Cell sampling uses the dataset's
        random number generator so that repeated accesses of the same index
        (e.g., due to oversampling) yield different subsets of cells.

        Parameters
        ----------
        idx : int
            Index of the sample to retrieve.

        Returns
        -------
        sample_dict : dict
            Contains the keys ``cell_marker_ids``, ``cell_bins``, ``label``,
            ``subject``, and ``file_name``.
        """
        sample = self.samples[idx]
        label = sample["label_id"]
        file_path = sample["path"]
        # Read AnnData file
        ad = anndata.read_h5ad(file_path)
        marker_names = ad.var["marker_name"].astype(str).tolist()
        # Map marker names to global IDs using vocabulary
        marker_ids_all = [self.vocab.get(name, None) for name in marker_names]
        # Retain only markers present in the vocabulary
        valid_indices = [i for i, mid in enumerate(marker_ids_all) if mid is not None]
        valid_marker_ids = [marker_ids_all[i] for i in valid_indices]
        # Determine number of cells and sample cell indices using a
        # deterministic per‑sample seed.  The seed is derived from the
        # dataset's base seed, the subsample_id, and the dataset index.  This
        # ensures reproducible sampling regardless of DataLoader order.
        n_cells = ad.n_obs
        k = min(self.cells_per_sample, n_cells)
        sample_seed = int(self.seed + sample.get("subsample_id", 0) + idx * 131)
        rng = np.random.RandomState(sample_seed)
        if n_cells > 0:
            sampled_indices = rng.choice(n_cells, size=k, replace=False)
        else:
            sampled_indices = []
        cell_marker_ids = []
        cell_bins = []
        # Gather marker IDs and binned arcsinh expressions for each selected cell
        for c_idx in sampled_indices:
            # Extract expression values for valid markers
            if hasattr(ad.X, "toarray"):
                expr_row = ad.X[c_idx, :].toarray().flatten()
            else:
                expr_row = np.asarray(ad.X[c_idx, :]).flatten()
            # Apply arcsinh transformation
            expr_row = np.arcsinh(expr_row / self.arcsinh_cofactor)
            # Collect values only for valid markers
            vals = [expr_row[i] for i in valid_indices]
            # Further filter out marker IDs not present in the scaler mapping (id2idx)
            filtered_mids = []
            filtered_vals = []
            for mid, val in zip(valid_marker_ids, vals):
                if int(mid) in self.id2idx:
                    filtered_mids.append(int(mid))
                    filtered_vals.append(val)
            if not filtered_mids:
                continue
            # Convert marker IDs to contiguous indices (embedding positions) using id2idx mapping
            marker_idx = [self.id2idx[int(mid)] for mid in filtered_mids]
            # Bin expression values using per‑marker bin edges
            binned = self._bin_expression(filtered_mids, filtered_vals)
            # Ensure arrays are 1‑D
            cell_marker_ids.append(np.array(marker_idx, dtype=np.int64).reshape(-1))
            cell_bins.append(binned.reshape(-1))
        return {
            "cell_marker_ids": cell_marker_ids,
            "cell_bins": cell_bins,
            "label": label,
            "subject": sample.get("subject", None),
            "file_name": sample["file_name"],
        }