"""
Script to convert .h5ad files to Parquet format with selected marker
columns and a fixed number of sampled cells.  The resulting Parquet
files contain a unique ID for each sampled cell, a list of marker IDs
(as defined in a vocabulary JSON file), and a list of expression values
corresponding to those markers.

Usage:
    - Define `data_dirs` as a list of directories containing .h5ad
      files.
    - Set `vocab_file` to the path of the vocabulary JSON file.  This
      file must contain a mapping from marker names to integer IDs.
    - Adjust `n_cells` to the number of cells you want to sample from
      each .h5ad file (default is 10 000).
    - Set `output_dir` to the directory where you want the Parquet
      files written.  It will be created if it does not exist.

Example:
    data_dirs = [
        Path("/mnt/scratch/gn2301/FlowRepo/anndata/SDY1733"),
        Path("/mnt/scratch/gn2301/FlowRepo/anndata/SDY2011"),
    ]
    vocab_file = Path(
        "/workspaces/2025_syed_qadri/src/immune/preprocessing/vocab.json"
    )
    output_dir = Path("/mnt/scratch/gn2301/scb_combined/all_counts")
    n_cells = 10_000

    python process_h5ad_to_parquet.py

The script iterates over each .h5ad file in each specified directory,
reads the file with anndata, filters out marker columns not in the
vocabulary, samples cells if necessary, and writes a Parquet file.
Each file is named `file.stem + ".datatable.parquet"` and saved
into `output_dir`.

Note:
    This script assumes that the .h5ad files contain marker names
    in `adata.var["marker_name"]`.  If your marker names are stored
    under a different column, adjust the `marker_col` variable.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad


def process_h5ad_file(
    file_path: Path,
    vocab: dict,
    n_cells: int,
    output_dir: Path,
    marker_col: str = "marker_name",
    apply_arcsinh: bool = True,
) -> None:
    """Convert a single .h5ad file to a Parquet table.

    Parameters
    ----------
    file_path : Path
        Path to the .h5ad file.
    vocab : dict
        Mapping from marker names to integer IDs.
    n_cells : int
        Number of cells to sample.  If the dataset has fewer than
        `n_cells` observations, all observations are used.
    output_dir : Path
        Directory where the resulting Parquet file is written.
    marker_col : str, optional
        Column in `adata.var` containing marker names.  Defaults to
        "marker_name".
    """
    # Read the AnnData object
    adata = ad.read_h5ad(file_path)

    dataset_markers = set(adata.var["marker_name"])
    vocab_markers = set(vocab.keys())

    print("In dataset but not in vocab:")
    print(sorted(dataset_markers - vocab_markers))

    print("\nIn vocab but not in dataset:")
    print(sorted(vocab_markers - dataset_markers))

    # Ensure the marker column exists
    if marker_col not in adata.var.columns:
        print(f"Skipping {file_path.name}: '{marker_col}' not found in var")
        return

    # Determine which markers are in the vocabulary
    markers = adata.var[marker_col].tolist()
    # Build a list of (index, vocab_id) for markers that exist in the vocab
    selected_indices = []
    marker_ids = []
    for idx, marker in enumerate(markers):
        if marker in vocab:
            selected_indices.append(idx)
            marker_ids.append(vocab[marker])

    if not selected_indices:
        print(f"Skipping {file_path.name}: no matching markers found")
        return

    # Subset the data to the selected marker columns
    adata_subset = adata[:, selected_indices]

    # Sample cells: if dataset larger than n_cells, pick random subset
    n_obs = adata_subset.n_obs
    if n_obs > n_cells:
        sampled_obs = np.random.choice(n_obs, size=n_cells, replace=False)
        adata_subset = adata_subset[sampled_obs, :]

    # Extract expression values; assume X is a numpy matrix or sparse
    expressions = adata_subset.X
    if not isinstance(expressions, np.ndarray):
        expressions = expressions.toarray()
    # Optionally apply arcsinh transformation to the expression values
    if apply_arcsinh:
        expressions = np.arcsinh(expressions/5)

    # Prepare DataFrame
    df = pd.DataFrame(
        {
            "id": np.arange(adata_subset.n_obs),
            # Each row has the same marker_ids list; store a copy per row
            "marker": [marker_ids] * adata_subset.n_obs,
            "expressions": expressions.tolist(),
        }
    )

    # Write to Parquet
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{file_path.stem}.datatable.parquet"
    df.to_parquet(output_file)
    print(f"Saved {output_file}")


def main() -> None:
    # User-defined configuration
    data_dirs = [
        # Path("/mnt/scratch/gn2301/FlowRepo/anndata/lung_cancer"),
        # Path("/mnt/scratch/gn2301/FlowRepo/anndata/SDY1733"),
        # Path("/mnt/scratch/gn2301/FlowRepo/anndata/SDY2011"),
        # Path("/mnt/scratch/gn2301/FlowRepo/anndata/lung_cancer"),
        # Path("/mnt/scratch/gn2301/FlowRepo/anndata/SDY1708"),
        # Path("/mnt/scratch/gn2301/FlowRepo/adata/SDY997_CyTOF_only"),
        # Path("/mnt/scratch/gn2301/FlowRepo/anndata/SDY2015"),
        Path("/mnt/scratch/gn2301/FlowRepo/adata/SDY788_CyTOF_only"),
    ]
    vocab_file = Path(
        "/workspaces/2025_syed_qadri/src/immune/runs/SDY788/marker_vocab.json"
    )
    output_dir = Path("/workspaces/2025_syed_qadri/src/immune/runs/SDY788/parquet")
    n_cells = 10_000
    # Whether to apply arcsinh transformation to expression values before
    # saving them.  Set to True to enable transformation, False to leave
    # values unchanged.
    apply_arcsinh = True

    # Load vocabulary
    with open(vocab_file) as f:
        vocab = json.load(f)

    # Process each directory and each .h5ad file
    for data_dir in data_dirs:
        for h5ad_path in data_dir.glob("*.h5ad"):
            process_h5ad_file(
                file_path=h5ad_path,
                vocab=vocab,
                n_cells=n_cells,
                output_dir=output_dir,
                apply_arcsinh=apply_arcsinh,
            )


if __name__ == "__main__":
    main()