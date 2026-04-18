from typing import Dict, Optional, Union

import numpy as np
import torch
from scipy.sparse import issparse
import scanpy as sc
from scanpy.get import _get_obs_rep, _set_obs_rep
from anndata import AnnData

from scgpt import logger

class Preprocessor:
    """
    Prepare data into training, valid and test split. Normalize raw expression
    values, binning or using other transforms into the preset model input format.
    """

    def __init__(
        self,
        use_key: Optional[str] = None,
        filter_gene_by_counts: Union[int, bool] = False,
        filter_cell_by_counts: Union[int, bool] = False,
        normalize_total: Union[float, bool] = 1e4,
        result_normed_key: Optional[str] = "X_normed",
        log1p: bool = False,
        result_log1p_key: str = "X_log1p",
        subset_hvg: Union[int, bool] = False,
        hvg_use_key: Optional[str] = None,
        hvg_flavor: str = "seurat_v3",
        binning: Optional[int] = None,
        result_binned_key: str = "X_binned",
    ):
        r"""
        Set up the preprocessor, use the args to config the workflow steps.

        Args:
            use_key (str, optional):
                The key of AnnData to use for preprocessing.
            filter_gene_by_counts (int or bool, default: False):
                Whether to filter genes by counts. If int, filter genes with counts <= value.
            filter_cell_by_counts (int or bool, default: False):
                Whether to filter cells by counts. If int, filter cells with counts <= value.
            normalize_total (float or bool, default: 1e4):
                Whether to normalize the total counts of each cell to a specific value.
            result_normed_key (str, default: "X_normed"):
                The key of AnnData to store the normalized data. If None, will use normed data to replace the input.
            log1p (bool, default: False):
                Whether to apply log1p transform to the normalized data.
            result_log1p_key (str, default: "X_log1p"):
                The key of AnnData to store the log1p transformed data.
            subset_hvg (int or bool, default: False):
                Whether to subset highly variable genes.
            hvg_use_key (str, optional):
                The key of AnnData to use for calculating highly variable genes. If None, will use adata.X.
            hvg_flavor (str, default: "seurat_v3"):
                The flavor of highly variable genes selection.
            binning (int, optional):
                Whether to bin the data into discrete values of number of bins provided.
            result_binned_key (str, default: "X_binned"):
                The key of AnnData to store the binned data.
        """
        self.use_key = use_key
        self.filter_gene_by_counts = filter_gene_by_counts
        self.filter_cell_by_counts = filter_cell_by_counts
        self.normalize_total = normalize_total
        self.result_normed_key = result_normed_key
        self.log1p = log1p
        self.result_log1p_key = result_log1p_key
        self.subset_hvg = subset_hvg
        self.hvg_use_key = hvg_use_key
        self.hvg_flavor = hvg_flavor
        self.binning = binning
        self.result_binned_key = result_binned_key

    def __call__(self, adata: AnnData, batch_key: Optional[str] = None) -> Dict:
        """
        Preprocess the AnnData object according to the configured steps.
        """
        key_to_process = self.use_key
        # preliminary checks
        if key_to_process == "X":
            key_to_process = None  # scanpy APIs use None to refer to adata.X
        is_logged = self.check_logged(adata, obs_key=key_to_process)

        # step 1: filter genes
        if self.filter_gene_by_counts:
            logger.info("Filtering genes by counts ...")
            sc.pp.filter_genes(
                adata,
                min_counts=self.filter_gene_by_counts
                if isinstance(self.filter_gene_by_counts, int)
                else None,
            )

        # step 2: filter cells
        if isinstance(self.filter_cell_by_counts, int):
            logger.info("Filtering cells by counts ...")
            sc.pp.filter_cells(
                adata,
                min_counts=self.filter_cell_by_counts
                if isinstance(self.filter_cell_by_counts, int)
                else None,
            )

        # step 3: normalize total
        if self.normalize_total:
            logger.info("Normalizing total counts ...")
            normed_ = sc.pp.normalize_total(
                adata,
                target_sum=self.normalize_total
                if isinstance(self.normalize_total, float)
                else None,
                layer=key_to_process,
                inplace=False,
            )["X"]
            key_to_process = self.result_normed_key or key_to_process
            _set_obs_rep(adata, normed_, layer=key_to_process)

        # step 4: log1p
        if self.log1p:
            logger.info("Log1p transforming ...")
            if is_logged:
                logger.warning(
                    "The input data seems to be already log1p transformed. "
                    "Set `log1p=False` to avoid double log1p transform."
                )
            if self.result_log1p_key:
                _set_obs_rep(
                    adata,
                    _get_obs_rep(adata, layer=key_to_process),
                    layer=self.result_log1p_key,
                )
                key_to_process = self.result_log1p_key
            sc.pp.log1p(adata, layer=key_to_process)

        # step 5: subset HVGs if requested
        if self.subset_hvg:
            logger.info("Subsetting highly variable genes ...")
            if batch_key is None:
                logger.warning(
                    "No batch_key provided, will use all cells for HVG selection."
                )
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=self.subset_hvg if isinstance(self.subset_hvg, int) else None,
                batch_key=batch_key,
                flavor=self.hvg_flavor,
            )
            if isinstance(self.subset_hvg, int):
                adata.var["highly_variable"] = adata.var["highly_variable"][: self.subset_hvg]
            adata._inplace_subset_var(adata.var["highly_variable"])
            if key_to_process is not None and key_to_process in adata.layers:
                adata.layers[key_to_process] = adata.layers[key_to_process][:, adata.var["highly_variable"]]

        # step 6: binning (if requested)
        if self.binning:
            logger.info(f"Binning expression values into {self.binning} bins ...")
            # apply binning on the specified layer or X
            data_to_bin = _get_obs_rep(adata, layer=key_to_process)
            if issparse(data_to_bin):
                data_to_bin = data_to_bin.toarray()
            binned = np.apply_along_axis(lambda row: binning(row, self.binning), 1, data_to_bin)
            _set_obs_rep(adata, binned, layer=self.result_binned_key)
            key_to_process = self.result_binned_key

        return {"adata": adata, "key": key_to_process}

def binning(
    row: Union[np.ndarray, torch.Tensor], n_bins: int
) -> Union[np.ndarray, torch.Tensor]:
    """Binning the row into n_bins."""
    dtype = row.dtype
    return_np = False if isinstance(row, torch.Tensor) else True
    row = row.cpu().numpy() if isinstance(row, torch.Tensor) else row
    # TODO: use torch.quantile and torch.bucketize

    if row.min() <= 0:
        non_zero_ids = row.nonzero()
        non_zero_row = row[non_zero_ids]
        bins = np.quantile(non_zero_row, np.linspace(0, 1, n_bins - 1))
        non_zero_digits = _digitize(non_zero_row, bins)
        binned_row = np.zeros_like(row, dtype=np.int64)
        binned_row[non_zero_ids] = non_zero_digits
    else:
        bins = np.quantile(row, np.linspace(0, 1, n_bins - 1))
        binned_row = _digitize(row, bins)
    return torch.from_numpy(binned_row) if not return_np else binned_row.astype(dtype)

def _digitize(x: np.ndarray, bins: np.ndarray, side="one") -> np.ndarray:
    """
    Digitize the data into bins. This method spreads data uniformly when bins
    have same values.
    Args:
        x (np.ndarray): The data to digitize.
        bins (np.ndarray): The bins (thresholds) to use for digitization, in increasing order.
        side (str, optional): If "one", use left side for binning. If "both", use random side when bin edges equal.
    Returns:
        np.ndarray: The digitized data (integer bin indices).
    """
    assert x.ndim == 1 and bins.ndim == 1

    left_digits = np.digitize(x, bins)
    if side == "one":
        return left_digits

    right_digits = np.digitize(x, bins, right=True)
    rands = np.random.rand(len(x))  # uniform random numbers
    digits = rands * (right_digits - left_digits) + left_digits
    digits = np.ceil(digits).astype(np.int64)
    return digits
