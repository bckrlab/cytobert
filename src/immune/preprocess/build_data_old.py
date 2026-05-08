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
                  min_overlap,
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

    if len(pairs) < min_overlap:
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
def main():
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

    # NEW: sampling ratio
    SAMPLE_RATIO = 1   # 🔹 change this

    marker_col = "marker_name"

    arcsinh = True
    cofactor = 5
    min_overlap = 5

    with open(vocab_file) as f:
        vocab = json.load(f)

    id_to_marker = {v: k for k, v in vocab.items()}
    used_marker_ids = set()

    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Process datasets
    # --------------------------------------------------------
    for data_dir in data_dirs:

        logger.info("Processing dataset %s", data_dir.name)

        files = list(data_dir.glob("*.h5ad"))

        for f in files:

            df, mids = extract_cells(
                f,
                data_dir.name,
                vocab,
                marker_col,
                arcsinh,
                cofactor,
                min_overlap,
                SAMPLE_RATIO
            )

            if df is None:
                logger.warning("Skipping %s (insufficient markers)", f.name)
                continue

            used_marker_ids.update(mids)

            # add cell_id
            df.insert(0, "cell_id", np.arange(len(df)))

            # save per file (NOT per subject anymore)
            out_name = f"{data_dir.name}__{f.stem}.datatable.parquet"
            out_path = output_dir / out_name

            df.to_parquet(out_path, index=False)

            logger.info(
                "Saved %s (cells=%d)",
                out_path,
                len(df)
            )

    # --------------------------------------------------------
    # Save reduced vocab
    # --------------------------------------------------------
    reduced_vocab = {id_to_marker[i]: int(i) for i in used_marker_ids}

    with open(output_dir / "vocab.json", "w") as f:
        json.dump(reduced_vocab, f, indent=2)

    logger.info("Saved reduced vocab with %d markers", len(reduced_vocab))

    # --------------------------------------------------------
    # Save args
    # --------------------------------------------------------
    with open(output_dir / "args.json", "w") as f:
        json.dump({
            "sample_ratio": SAMPLE_RATIO,
            "arcsinh": arcsinh,
            "cofactor": cofactor,
            "min_overlap": min_overlap,
            "balancing": False
        }, f, indent=2)


if __name__ == "__main__":
    main()