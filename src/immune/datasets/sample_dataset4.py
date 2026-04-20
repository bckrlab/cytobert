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


# class SampleDatasetH5AD(Dataset):
#     """
#     Sample‑wise classification dataset for .h5ad files with arcsinh scaling and
#     dynamic binning.

#     This dataset expects a directory of AnnData (.h5ad) files and a label CSV
#     mapping those files to subject IDs and class labels.  Marker names are
#     mapped to integer IDs via a provided vocabulary JSON.  Expression values
#     are transformed using an arcsinh function and discretised into bins
#     computed from the dataset itself.  Unknown markers (not found in the
#     vocabulary) are ignored during expression binning.

#     Parameters
#     ----------
#     data_dir : str
#         Directory containing .h5ad files for fine‑tuning.
#     vocab_json : str
#         Path to a JSON file mapping marker names to integer IDs.  This
#         vocabulary must be compatible with the pre‑trained ImmuneFM model.
#     label_csv : str
#         CSV file with columns ``subject``, ``file_name``, and a label
#         column (``label`` or ``labels``).  ``file_name`` entries must
#         correspond exactly to the .h5ad filenames in ``data_dir``.
#     cells_per_sample : int, optional
#         Number of cells to randomly sample from each file for training.
#         Default is 512.
#     n_subsamples : int, optional
#         Number of independent subsamples to draw from each file (useful
#         for data augmentation).  Default is 1.
#     n_bins : int, optional
#         Number of bins to discretise expression values.  Must match the
#         number of bins expected by the pre‑trained ImmuneFM model.  If
#         ``pretrain_run_dir`` is provided, this parameter will be ignored
#         and derived from the pre‑training scaler instead.  Default is 64.
#     arcsinh_cofactor : float, optional
#         Cofactor used in the arcsinh transformation: ``arcsinh(x / cofactor)``.
#         Default is 5.0.
#     sample_ratio : float, optional
#         Fraction of cells to sample from each file when computing per‑marker
#         min/max for binning.  Reducing this ratio speeds up scaler
#         computation on large datasets.  Default is 0.01 (1%).
#     seed : int, optional
#         Random seed for reproducible cell sampling.  Default is 0.
#     """

#     def __init__(
#         self,
#         data_dir: str,
#         vocab_json: str,
#         label_csv: str,
#         cells_per_sample: int = 512,
#         n_subsamples: int = 1,
#         n_bins: int = 64,
#         arcsinh_cofactor: float = 5.0,
#         sample_ratio: float = 0.01,
#         seed: int = 0,
#         pretrain_run_dir: Union[str, None] = None,
#     ):
#         if anndata is None:
#             raise ImportError(
#                 "anndata is required to use SampleDatasetH5AD but is not installed."
#             )
#         self.data_dir = data_dir
#         self.cells_per_sample = cells_per_sample
#         self.n_subsamples = max(1, n_subsamples)
#         self.arcsinh_cofactor = arcsinh_cofactor
#         self.sample_ratio = sample_ratio
#         # Store the base seed; a deterministic per‑sample seed will be
#         # computed in ``__getitem__`` to ensure reproducible cell sampling.
#         self.seed = seed

#         # Load vocabulary mapping marker names to integer IDs
#         with open(vocab_json, "r") as f:
#             vocab = json.load(f)
#         # normalise keys to strings (json keys are already strings)
#         self.vocab = {str(k): int(v) for k, v in vocab.items()}

#         # ------------------------------------------------------------
#         # Load label file
#         # ------------------------------------------------------------
#         label_df = pd.read_csv(label_csv)
#         if "label" in label_df.columns:
#             label_col = "label"
#         elif "labels" in label_df.columns:
#             label_col = "labels"
#         else:
#             raise ValueError("label_csv must contain a 'label' or 'labels' column")
#         self.labels = sorted(label_df[label_col].unique().tolist())
#         self.label_to_id = {l: i for i, l in enumerate(self.labels)}

#         # Build list of base samples (h5ad file paths, subjects, label IDs)
#         base_samples = []
#         for _, row in label_df.iterrows():
#             file_name = row["file_name"]
#             subject = row.get("subject", None)
#             label_name = row[label_col]
#             label_id = self.label_to_id[label_name]
#             # Locate the h5ad file: we expect exact match of file_name in data_dir
#             # Remove any extension to allow referencing .fcs, .parquet etc.
#             base_name = os.path.splitext(file_name)[0]
#             # Try with .h5ad extension
#             cand1 = f"{base_name}.h5ad"
#             # Also check if file_name already ends with .h5ad
#             cand2 = file_name if file_name.lower().endswith(".h5ad") else None
#             found_path = None
#             for cand in [cand2, cand1]:
#                 if cand is None:
#                     continue
#                 cand_path = os.path.join(self.data_dir, cand)
#                 if os.path.isfile(cand_path):
#                     found_path = cand_path
#                     break
#             if found_path is None:
#                 raise FileNotFoundError(
#                     f"Could not find an h5ad file for '{file_name}' in {self.data_dir}. "
#                     f"Tried candidates: {cand1}, {cand2}"
#                 )
#             base_samples.append(
#                 {
#                     "file_name": file_name,
#                     "subject": subject,
#                     "label_id": label_id,
#                     "path": found_path,
#                 }
#             )

#         # Create replicated samples for n_subsamples
#         self.samples = []
#         for base in base_samples:
#             for j in range(self.n_subsamples):
#                 sample_copy = base.copy()
#                 sample_copy["subsample_id"] = j
#                 self.samples.append(sample_copy)

#         # ------------------------------------------------------------
#         # Compute per‑marker min/max and bin edges for the fine‑tuning data
#         # ------------------------------------------------------------
#         # Determine number of bins from pre‑training, if provided
#         if pretrain_run_dir is not None:
#             # Load bin edges from pretraining scaler directory to get n_bins
#             scaler_path = os.path.join(pretrain_run_dir, "scaler_robust__uniform", "bin_edges.npy")
#             if not os.path.isfile(scaler_path):
#                 raise FileNotFoundError(
#                     f"Could not find bin_edges.npy in {pretrain_run_dir}/scaler_uniform__robust."
#                 )
#             bin_edges_pretrain = np.load(scaler_path)
#             # n_bins is number of columns minus one
#             n_bins = int(bin_edges_pretrain.shape[1] - 1)
#         self.n_bins = int(n_bins)

#         # Collect expression values per marker ID for scaler computation
#         marker_values: dict[int, list] = defaultdict(list)

#         # Use a local RNG for computing the scaler.  We do not reuse the
#         # per‑sample seed here because scaler computation should be
#         # deterministic given the provided seed.
#         scaler_rng = np.random.RandomState(seed)
#         # Iterate over all h5ad files and sample cells for scaler
#         for sample in base_samples:
#             file_path = sample["path"]
#             # Load AnnData file
#             ad = anndata.read_h5ad(file_path)
#             # Ensure marker_name field exists
#             if "marker_name" not in ad.var:
#                 raise ValueError(
#                     f"AnnData file {file_path} does not contain 'marker_name' in adata.var"
#                 )
#             marker_names = ad.var["marker_name"].astype(str).tolist()
#             # Map marker names to marker IDs via vocabulary; build index mapping for quick lookup
#             marker_ids = [self.vocab.get(name, None) for name in marker_names]
#             # Some marker names may not be in vocab; we ignore them for scaling
#             # Determine number of cells and sample indices
#             n_cells = ad.n_obs
#             n_sample = max(1, int(n_cells * self.sample_ratio))
#             # Randomly sample cells for computing scaler using local RNG
#             cell_indices = scaler_rng.choice(n_cells, size=n_sample, replace=False)
#             # Extract expression matrix for sampled cells
#             # ad.X can be sparse or dense; convert each row to array
#             for idx in cell_indices:
#                 # Extract row as 1D array
#                 if hasattr(ad.X, "toarray"):
#                     expr = ad.X[idx, :].toarray().flatten()
#                 else:
#                     expr = np.asarray(ad.X[idx, :]).flatten()
#                 # Apply arcsinh transformation
#                 expr = np.arcsinh(expr / self.arcsinh_cofactor)
#                 # Iterate over markers and accumulate values
#                 for m_idx, mid in enumerate(marker_ids):
#                     if mid is None:
#                         continue  # skip unknown marker
#                     val = expr[m_idx]
#                     marker_values[mid].append(float(val))

#         # Sort marker IDs for consistent ordering
#         marker_ids_sorted = sorted(marker_values.keys())
#         # If some markers from vocab are not present in data, they will be missing
#         # We still include them with zero values for bins
#         # Compute min/max/bin edges per marker
#         min_per_marker = np.zeros(len(marker_ids_sorted), dtype=np.float32)
#         max_per_marker = np.zeros(len(marker_ids_sorted), dtype=np.float32)
#         bin_edges = np.zeros((len(marker_ids_sorted), self.n_bins + 1), dtype=np.float32)
#         EPS = 1e-6
#         for i, mid in enumerate(marker_ids_sorted):
#             vals = np.asarray(marker_values[mid], dtype=np.float32)
#             if vals.size == 0:
#                 # If no values observed, set a default range [0, 1]
#                 mn, mx = 0.0, 1.0
#             else:
#                 mn, mx = float(vals.min()), float(vals.max())
#                 if mx - mn < EPS:
#                     mx = mn + EPS
#             min_per_marker[i] = mn
#             max_per_marker[i] = mx
#             bin_edges[i] = np.linspace(mn, mx, self.n_bins + 1, dtype=np.float32)

#         # Save scaler arrays on the dataset instance
#         self.min_vals = min_per_marker
#         self.max_vals = max_per_marker
#         self.bin_edges = bin_edges

#         # Build id2idx mapping from marker ID to index into scaler arrays
#         # Unknown marker IDs default to index 0.  This mapping only includes
#         # markers observed in the dataset; unknown markers from the vocabulary
#         # will be mapped to index 0 (which has arbitrary scaler).
#         self.id2idx: dict[int, int] = {int(mid): idx for idx, mid in enumerate(marker_ids_sorted)}

#     def __len__(self) -> int:
#         return len(self.samples)

#     def _bin_expression(self, marker_ids: list, expr_values: list) -> np.ndarray:
#         """
#         Bin expression values for a single cell using per‑marker bin edges.

#         Parameters
#         ----------
#         marker_ids : list of int
#             Vocabulary marker IDs for this cell.
#         expr_values : list or array of float
#             Arcsinh‑transformed expression values corresponding to the marker IDs.

#         Returns
#         -------
#         bins : np.ndarray
#             Array of integer bin indices corresponding to each marker.
#         """
#         bins = np.zeros(len(marker_ids), dtype=np.int64)
#         for i, (mid, val) in enumerate(zip(marker_ids, expr_values)):
#             m_idx = self.id2idx.get(int(mid), 0)
#             edges = self.bin_edges[m_idx]
#             # np.digitize returns bin index in [1, n_bins+1]
#             b = np.digitize(val, edges) - 1
#             if b < 0:
#                 b = 0
#             elif b >= self.n_bins:
#                 b = self.n_bins - 1
#             bins[i] = b
#         return bins

#     def __getitem__(self, idx: int) -> dict:
#         """
#         Return a dictionary containing per‑cell marker indices, binned expressions,
#         and metadata for a single sample.  Cell sampling uses the dataset's
#         random number generator so that repeated accesses of the same index
#         (e.g., due to oversampling) yield different subsets of cells.

#         Parameters
#         ----------
#         idx : int
#             Index of the sample to retrieve.

#         Returns
#         -------
#         sample_dict : dict
#             Contains the keys ``cell_marker_ids``, ``cell_bins``, ``label``,
#             ``subject``, and ``file_name``.
#         """
#         sample = self.samples[idx]
#         label = sample["label_id"]
#         file_path = sample["path"]
#         # Read AnnData file
#         ad = anndata.read_h5ad(file_path)
#         marker_names = ad.var["marker_name"].astype(str).tolist()
#         # Map marker names to global IDs using vocabulary
#         marker_ids_all = [self.vocab.get(name, None) for name in marker_names]
#         # Retain only markers present in the vocabulary
#         valid_indices = [i for i, mid in enumerate(marker_ids_all) if mid is not None]
#         valid_marker_ids = [marker_ids_all[i] for i in valid_indices]
#         # Determine number of cells and sample cell indices using a
#         # deterministic per‑sample seed.  The seed is derived from the
#         # dataset's base seed, the subsample_id, and the dataset index.  This
#         # ensures reproducible sampling regardless of DataLoader order.
#         n_cells = ad.n_obs
#         k = min(self.cells_per_sample, n_cells)
#         sample_seed = int(self.seed + sample.get("subsample_id", 0) + idx * 131)
#         rng = np.random.RandomState(sample_seed)
#         if n_cells > 0:
#             sampled_indices = rng.choice(n_cells, size=k, replace=False)
#         else:
#             sampled_indices = []
#         cell_marker_ids = []
#         cell_bins = []
#         # Gather marker IDs and binned arcsinh expressions for each selected cell
#         for c_idx in sampled_indices:
#             # Extract expression values for valid markers
#             if hasattr(ad.X, "toarray"):
#                 expr_row = ad.X[c_idx, :].toarray().flatten()
#             else:
#                 expr_row = np.asarray(ad.X[c_idx, :]).flatten()
#             # Apply arcsinh transformation
#             expr_row = np.arcsinh(expr_row / self.arcsinh_cofactor)
#             # Collect values only for valid markers
#             vals = [expr_row[i] for i in valid_indices]
#             # Further filter out marker IDs not present in the scaler mapping (id2idx)
#             filtered_mids = []
#             filtered_vals = []
#             for mid, val in zip(valid_marker_ids, vals):
#                 if int(mid) in self.id2idx:
#                     filtered_mids.append(int(mid))
#                     filtered_vals.append(val)
#             if not filtered_mids:
#                 continue
#             # Convert marker IDs to contiguous indices (embedding positions) using id2idx mapping
#             marker_idx = [self.id2idx[int(mid)] for mid in filtered_mids]
#             # Bin expression values using per‑marker bin edges
#             binned = self._bin_expression(filtered_mids, filtered_vals)
#             # Ensure arrays are 1‑D
#             cell_marker_ids.append(np.array(marker_idx, dtype=np.int64).reshape(-1))
#             cell_bins.append(binned.reshape(-1))
#         return {
#             "cell_marker_ids": cell_marker_ids,
#             "cell_bins": cell_bins,
#             "label": label,
#             "subject": sample.get("subject", None),
#             "file_name": sample["file_name"],
#         }

# #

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

        rng = np.random.RandomState(self.seed + idx * 131)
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