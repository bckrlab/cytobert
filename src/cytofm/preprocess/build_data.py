import logging
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import anndata as ad

logger = logging.getLogger("h5ad_builder")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


# ------------------------------------------------------------
# Extract cells (UPDATED)
# ------------------------------------------------------------
def extract_cells(file_path, dataset_name,
                  vocab, marker_col,
                  arcsinh, cofactor,
                  min_markers,
                  sample_ratio):

    adata = ad.read_h5ad(file_path)

    # -----------------------------
    # Marker alignment
    # -----------------------------
    if marker_col not in adata.var.columns:
        return None, None

    markers = list(map(str, adata.var[marker_col]))

    pairs = []
    for i, m in enumerate(markers):
        if m in vocab:
            pairs.append((vocab[m], i))

    if len(pairs) < min_markers:
        return None, None

    pairs.sort(key=lambda x: x[0])

    marker_ids = [p[0] for p in pairs]
    idx = [p[1] for p in pairs]

    # -----------------------------
    # Extract matrix
    # -----------------------------
    X = adata[:, idx].X

    if not isinstance(X, np.ndarray):
        X = X.toarray()

    X = X.astype(np.float32)

    if arcsinh:
        X = np.arcsinh(X / cofactor)

    n_cells = X.shape[0]

    # -----------------------------
    # NEW: percentage sampling
    # -----------------------------
    n_sample = max(1, int(n_cells * sample_ratio))

    rng = np.random.default_rng(42)
    idx_sample = rng.choice(n_cells, size=n_sample, replace=False)

    X = X[idx_sample]

    # -----------------------------
    # Metadata (ALL obs columns)
    # -----------------------------
    obs_df = adata.obs.iloc[idx_sample].reset_index(drop=True)

    df = pd.DataFrame({
        "marker": [marker_ids] * X.shape[0],
        "expressions": X.tolist(),
        "n_markers": len(marker_ids),
        "dataset": dataset_name,
        "source_file": file_path.name
    })

    # merge all obs metadata
    df = pd.concat([df, obs_df], axis=1)

    return df, marker_ids


# ------------------------------------------------------------
# Main builder (UPDATED)
# ------------------------------------------------------------
def build_data(
    data_root: str,
    run_dir: str,
    vocab_file: str,
    marker_col: str = "marker_name",
    arcsinh: bool = True,
    cofactor: float = 5.0,
    min_markers: int = 5,
    sample_ratio: float = 1.0,
) -> None:
    """
    Convert a collection of per-subject anndata (.h5ad) files into a set of
    parquet files suitable for downstream pretraining. The resulting parquet
    files and metadata will be placed under ``run_dir``.

    Parameters
    ----------
    data_root : str
        Path to the directory containing one or more subdirectories. Each
        subdirectory is treated as a dataset and should contain one or more
        .h5ad files.
    run_dir : str
        Path to the output directory where a ``parquet`` subdirectory will be
        created. All converted parquet files as well as the reduced vocab and
        argument configuration will be saved under this directory.
    vocab_file : str
        Path to the JSON file containing the marker vocabulary mapping
        marker names to integer indices.
    marker_col : str, optional
        Column name in ``adata.var`` that contains marker names. Defaults to
        ``marker_name``.
    arcsinh : bool, optional
        Whether to apply arcsinh transformation (with the given ``cofactor``).
        Defaults to ``True``.
    cofactor : float, optional
        Cofactor used when applying arcsinh scaling. Defaults to ``5.0``.
    min_markers : int, optional
        Minimum number of markers required for a .h5ad file to be
        processed. Files with fewer markers will be skipped.
        Defaults to ``5``.
    sample_ratio : float, optional
        Fraction of cells to sample from each .h5ad file. Defaults to ``1.0``
        (use all cells). Sampling uses a fixed random seed internally.
    """
    data_root = Path(data_root)
    run_dir = Path(run_dir)
    parquet_dir = run_dir / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    # load full vocab
    with open(vocab_file) as f:
        vocab = json.load(f)

    id_to_marker = {v: k for k, v in vocab.items()}
    used_marker_ids = set()

    # iterate over dataset directories
    for dataset_dir in sorted([d for d in data_root.iterdir() if d.is_dir()]):
        logger.info("Processing dataset %s", dataset_dir.name)

        files = list(dataset_dir.glob("*.h5ad"))

        for f in files:
            df, mids = extract_cells(
                f,
                dataset_dir.name,
                vocab,
                marker_col,
                arcsinh,
                cofactor,
                min_markers,
                sample_ratio,
            )
            if df is None:
                logger.warning("Skipping %s (insufficient markers)", f.name)
                continue

            used_marker_ids.update(mids)

            # add cell_id
            df.insert(0, "cell_id", np.arange(len(df)))

            # save per file (NOT per subject anymore)
            out_name = f"{dataset_dir.name}__{f.stem}.datatable.parquet"
            out_path = parquet_dir / out_name

            df.to_parquet(out_path, index=False)

            logger.info("Saved %s (cells=%d)", out_path, len(df))

    # # Save reduced vocab to run_dir
    # reduced_vocab = {id_to_marker[i]: int(i) for i in used_marker_ids}
    # with open(run_dir / "vocab.json", "w") as f:
    #     json.dump(reduced_vocab, f, indent=2)
    # logger.info("Saved reduced vocab with %d markers", len(reduced_vocab))

    # Save args used for building
    with open(run_dir / "args.json", "w") as f:
        json.dump(
            {
                "sample_ratio": sample_ratio,
                "arcsinh": arcsinh,
                "cofactor": cofactor,
                "min_markers": min_markers,
                "balancing": False,
            },
            f,
            indent=2,
        )


def main():
    """
    Legacy entry point for standalone use. This simply calls ``build_data()``
    with the hard-coded parameters that were previously defined in the original
    script. These constants remain here for backward compatibility.
    """
    PARENT_DIR = Path("/mnt/scratch/gn2301/FlowRepo/anndata5")
    data_dirs = [
        PARENT_DIR / "SDY1479",
        PARENT_DIR / "SDY1535",
        PARENT_DIR / "SDY1708",
        PARENT_DIR / "SDY1733",
        PARENT_DIR / "SDY2011",
        PARENT_DIR / "SDY2015",
        PARENT_DIR / "SDY207",
        PARENT_DIR / "SDY2189",
        PARENT_DIR / "SDY788",
        PARENT_DIR / "SDY997",
    ]
    vocab_file = Path("/workspaces/2025_syed_qadri/src/immune/pretrain_data/vocab.json")
    output_dir = Path("/workspaces/2025_syed_qadri/src/immune/pretrain_data2")
    sample_ratio = 1
    marker_col = "marker_name"
    arcsinh = True
    cofactor = 5
    min_markers = 5

    # In legacy mode, treat data_root as the common parent directory and ignore run_dir distinction
    build_data(
        data_root=PARENT_DIR,
        run_dir=output_dir,
        vocab_file=vocab_file,
        marker_col=marker_col,
        arcsinh=arcsinh,
        cofactor=cofactor,
        min_markers=min_markers,
        sample_ratio=sample_ratio,
    )


if __name__ == "__main__":
    main()