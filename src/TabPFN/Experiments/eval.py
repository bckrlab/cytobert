#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Sample-wise cytometry classification with TabPFN using (Stratified) Group K-Fold CV.

Key features:

- Each .h5ad file is treated as one ``sample``.
- For each sample, user-selected markers are chosen from ``adata.var['marker_name']``.
- Cells are subsampled (with or without replacement) to a fixed number, optionally followed by an ``arcsinh`` transformation with user-defined cofactor.
- Multiple summary statistics (mean, median, max, min, std) can be computed per marker. The user can enable/disable individual statistics via configuration flags. The resulting sample-level embedding has length ``len(markers_present) * num_enabled_stats``.
- GroupKFold or StratifiedGroupKFold CV ensures that the same subject never appears in both train and test splits. The classifier supports binary or multiclass labels.
- Per-fold metrics include accuracy, balanced accuracy and AUC (binary or multiclass). Summary CSV files report mean, standard deviation and variance across folds.
"""

import os
import glob
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Callable

import numpy as np
import pandas as pd

import anndata as ad
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    classification_report,
    balanced_accuracy_score,
)
from sklearn.model_selection import GroupKFold

# Try stratified group k-fold if available (better class balance across folds)
try:
    from sklearn.model_selection import StratifiedGroupKFold
    HAS_STRATIFIED_GROUP_KFOLD = True
except Exception:
    HAS_STRATIFIED_GROUP_KFOLD = False

import matplotlib.pyplot as plt

from tabpfn import TabPFNClassifier


# -----------------------------
# User config (EDIT HERE)
# -----------------------------
@dataclass
class Config:
    data_dir: str = "/mnt/scratch/gn2301/FlowRepo/anndata/SDY2015"
    labels_csv: str = "/workspaces/2025_syed_qadri/src/immune/runs/SDY2015/labels.csv"  # <-- EDIT
    output_dir: str = "./save/tabpfn_SDY2015"

    # CV
    n_folds: int = 5
    random_seed: int = 42

    # Sampling
    cells_per_sample: int = 10_000
    sample_with_replacement_if_needed: bool = True  # if sample has < cells_per_sample
    use_layer: Optional[str] = None  # set to None to force adata.X

    # Marker selection (from adata.var["marker_name"])
    markers: List[str] = None

    # Optional transform (often used in cytometry)
    apply_arcsinh: bool = False
    arcsinh_cofactor: float = 5.0

    # Statistical features to compute per marker
    # Set these flags to True/False to include/exclude corresponding statistic.
    # By default, mean pooling is used to reproduce previous behavior.
    use_mean: bool = False
    use_median: bool = False
    use_max: bool = True
    use_min: bool = False
    use_std: bool = False

    # TabPFN settings
    device: str = "cuda"  # "cuda" if available
    ensemble_configs: int = 32

    # Outputs
    save_confusion_png: bool = True
    save_confusion_csv: bool = True
    verbose: bool = True


# CFG = Config(markers=[
#   "CCR4", "CCR7", "CD11c", "CD123", "CD127", "CD14", "CD16", "CD19", "CD20", "CD25", "CD27", "CD28", "CD3", "CD33", "CD38", "CD4", 
#   "CD40L", "CD45RA", "CD49b", "CD56", "CD69", "CD8", "CD86", "CXCR3", "HLADR", "IFNg", "IL10", "IL17", "IL2", "IL4", "LAG3", "TNF"])

CFG = Config(markers=[
  "CCR4", "CCR7", "CD11c", "CD123", "CD127", "CD14", "CD16", "CD19", "CD20", "CD25", "CD27", "CD28", "CD3", "CD33", "CD38", "CD4", 
  "CD40L", "CD45RA", "CD49b", "CD56", "CD69", "CD8", "CD86", "CXCR3", "HLADR", "IFNg", "IL10", "IL17", "IL2", "IL4", "LAG3", "TNF"])


# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def base_stem(filename: str) -> str:
    """Return the base name without extension."""
    return os.path.splitext(os.path.basename(filename))[0]


def resolve_label_table(labels_csv: str) -> pd.DataFrame:
    """
    Expect CSV columns:
      labels, subject, file_name
    where file_name looks like 298708.fcs (or similar).
    """
    df = pd.read_csv(labels_csv)
    required = {"labels", "subject", "file_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"labels_csv missing columns: {missing}. Found columns: {list(df.columns)}")

    # Normalize file key to stem (e.g., "298708" from "298708.fcs")
    df["file_stem"] = df["file_name"].astype(str).apply(base_stem)

    # Basic cleanup
    df["labels"] = df["labels"].astype(str)
    df["subject"] = df["subject"].astype(str)
    return df


def list_h5ad_files(data_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(data_dir, "*.h5ad")))
    if not files:
        raise FileNotFoundError(f"No .h5ad files found in: {data_dir}")
    return files


def select_matrix(adata: ad.AnnData, use_layer: Optional[str]) -> np.ndarray:
    """
    Choose matrix:
    - If use_layer is not None and exists -> adata.layers[use_layer]
    - Else -> adata.X
    Return as dense numpy array (float32).
    """
    if use_layer is not None and use_layer in adata.layers:
        X = adata.layers[use_layer]
    else:
        if use_layer is not None and use_layer not in adata.layers:
            warnings.warn(f"Layer '{use_layer}' not found. Falling back to adata.X")
        X = adata.X

    # Convert sparse -> dense if needed
    try:
        import scipy.sparse as sp
        if sp.issparse(X):
            X = X.toarray()
    except Exception:
        pass

    X = np.asarray(X, dtype=np.float32)
    return X


def get_marker_indices(adata: ad.AnnData, desired_markers: List[str]) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Returns:
      idx: indices into adata.var rows for the desired markers (in desired order)
      present: markers that were found
      missing: markers not found
    """
    if "marker_name" not in adata.var.columns:
        raise KeyError("adata.var does not contain 'marker_name' column")

    marker_series = adata.var["marker_name"].astype(str).values
    marker_to_idx: Dict[str, int] = {m: i for i, m in enumerate(marker_series)}

    present = []
    idx = []
    missing = []
    for m in desired_markers:
        if m in marker_to_idx:
            present.append(m)
            idx.append(marker_to_idx[m])
        else:
            missing.append(m)

    return np.array(idx, dtype=int), present, missing


def subsample_cells(X: np.ndarray, n_cells: int, rng: np.random.Generator, replace_if_needed: bool) -> np.ndarray:
    """
    X: (cells, markers)
    Return: subsampled X_sub of shape (n_cells, markers) if possible.
    """
    total = X.shape[0]
    if total == 0:
        raise ValueError("Sample has 0 cells after loading/processing")

    if total >= n_cells:
        idx = rng.choice(total, size=n_cells, replace=False)
        return X[idx]
    else:
        if replace_if_needed:
            idx = rng.choice(total, size=n_cells, replace=True)
            return X[idx]
        else:
            warnings.warn(f"Sample has only {total} cells < {n_cells}. Using all cells.")
            return X


def compute_sample_embedding(
    h5ad_path: str,
    markers: List[str],
    rng: np.random.Generator,
    cells_per_sample: int,
    replace_if_needed: bool,
    use_layer: Optional[str],
    apply_arcsinh: bool,
    arcsinh_cofactor: float,
    stat_funcs: List[Tuple[str, Callable]],
) -> Tuple[np.ndarray, List[str]]:
    """
    Loads one .h5ad file, selects markers, subsamples cells and computes specified statistics
    per marker. The returned embedding contains concatenated statistics in the order of
    ``stat_funcs`` for each marker in the order encountered.

    Args:
        h5ad_path: path to .h5ad file
        markers: list of marker names to select
        rng: numpy random generator for reproducible subsampling
        cells_per_sample: number of cells to subsample
        replace_if_needed: whether to sample with replacement if there are fewer cells than required
        use_layer: name of adata layer to use or None to use adata.X
        apply_arcsinh: whether to apply arcsinh transformation to cell values
        arcsinh_cofactor: cofactor for arcsinh transform
        stat_funcs: list of (name, function) tuples specifying statistics to compute

    Returns:
        emb: 1D numpy array containing the concatenated statistics for each marker.
             The length is ``len(present_markers) * len(stat_funcs)``.
        present_markers: list of marker names actually present in the sample (in order)
    """
    adata = ad.read_h5ad(h5ad_path)

    X = select_matrix(adata, use_layer=use_layer)

    # Identify indices of desired markers present in this file
    marker_idx, present, missing = get_marker_indices(adata, markers)
    if len(present) == 0:
        raise ValueError(f"No desired markers found in {h5ad_path}. Missing: {missing}")

    if missing:
        # Robust behavior: warn, continue with available markers
        warnings.warn(
            f"{os.path.basename(h5ad_path)} missing markers: {missing}. "
            f"Using present markers only: {present}"
        )

    # Select only the present marker columns
    X = X[:, marker_idx]  # (cells, present_markers)

    # Apply optional arcsinh transform
    if apply_arcsinh:
        X = np.arcsinh(X / float(arcsinh_cofactor)).astype(np.float32)

    # Subsample cells (rows)
    X_sub = subsample_cells(X, cells_per_sample, rng, replace_if_needed)

    # Compute statistics per marker
    n_markers = X_sub.shape[1]
    n_stats = len(stat_funcs)
    # Preallocate list for performance
    feats = []
    for col_idx in range(n_markers):
        col_vals = X_sub[:, col_idx]
        for _, func in stat_funcs:
            # Apply the statistic function once and ensure scalar output as float32
            result = func(col_vals)
            if isinstance(result, np.ndarray):
                val = result.astype(np.float32)
            else:
                val = np.float32(result)
            feats.append(val)
    emb = np.array(feats, dtype=np.float32)

    return emb, present


def plot_and_save_confusion(
    cm: np.ndarray,
    class_names: List[str],
    out_png: str,
    title: str
) -> None:
    fig = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    # annotate
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def auc_multiclass_safe(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> float:
    """
    Compute AUC for binary or multiclass.
    - Binary: use positive class probability
    - Multiclass: macro-OVR
    """
    if n_classes == 2:
        # proba shape: (n_samples, 2) -> take proba[:,1]
        return roc_auc_score(y_true, proba[:, 1])
    else:
        # multiclass OVR macro
        return roc_auc_score(y_true, proba, multi_class="ovr", average="macro")


# -----------------------------
# Main
# -----------------------------
def main(cfg: Config) -> None:
    ensure_dir(cfg.output_dir)
    folds_dir = os.path.join(cfg.output_dir, "folds")
    ensure_dir(folds_dir)

    rng = np.random.default_rng(cfg.random_seed)

    # Load labels table
    label_df = resolve_label_table(cfg.labels_csv)

    # List .h5ad files and match to labels
    h5ad_files = list_h5ad_files(cfg.data_dir)
    h5ad_map = {base_stem(p): p for p in h5ad_files}

    # Keep only those with labels
    matched = label_df[label_df["file_stem"].isin(h5ad_map.keys())].copy()
    if matched.empty:
        raise ValueError("No labeled files matched any .h5ad file stems. "
                         "Check that labels.csv file_name stems match .h5ad filenames.")

    # Add actual path
    matched["h5ad_path"] = matched["file_stem"].map(h5ad_map)

    if cfg.verbose:
        print(f"[INFO] Found {len(h5ad_files)} .h5ad files in dir")
        print(f"[INFO] Matched {len(matched)} labeled samples")

    # Encode labels (supports binary or multiclass)
    le = LabelEncoder()
    y_all = le.fit_transform(matched["labels"].values)
    groups_all = matched["subject"].values
    paths_all = matched["h5ad_path"].values

    class_names = list(le.classes_)
    n_classes = len(class_names)

    if cfg.verbose:
        print(f"[INFO] Num classes: {n_classes} -> {class_names}")
        print(f"[INFO] Num subjects: {len(np.unique(groups_all))}")

    # Build sample embeddings matrix (one row per file)
    embeddings = []
    markers_used_ref = None  # ensure consistent marker order across samples (after missing markers)
    kept_rows = []  # indices in matched we kept (in case we drop any samples)

    # Determine which statistics to compute based on config flags
    stat_funcs: List[Tuple[str, callable]] = []
    if cfg.use_mean:
        stat_funcs.append(("mean", np.mean))
    if cfg.use_median:
        stat_funcs.append(("median", np.median))
    if cfg.use_max:
        stat_funcs.append(("max", np.max))
    if cfg.use_min:
        stat_funcs.append(("min", np.min))
    if cfg.use_std:
        stat_funcs.append(("std", np.std))
    if len(stat_funcs) == 0:
        raise ValueError("No statistics selected. Set at least one of use_mean/use_median/use_max/use_min/use_std to True.")

    # Compute per-sample embeddings
    for i, p in enumerate(paths_all):
        try:
            emb, present = compute_sample_embedding(
                h5ad_path=p,
                markers=cfg.markers,
                rng=rng,
                cells_per_sample=cfg.cells_per_sample,
                replace_if_needed=cfg.sample_with_replacement_if_needed,
                use_layer=cfg.use_layer,
                apply_arcsinh=cfg.apply_arcsinh,
                arcsinh_cofactor=cfg.arcsinh_cofactor,
                stat_funcs=stat_funcs,
            )

            # Enforce consistent feature set across samples:
            # If any sample is missing markers, 'present' could differ.
            # Robust strategy: intersect across all samples by dropping to common marker set.
            # We'll do a two-pass approach:
            if markers_used_ref is None:
                markers_used_ref = present
                embeddings.append(emb)
                kept_rows.append(i)
            else:
                if present != markers_used_ref:
                    # Align to common markers by intersecting, warning user.
                    common = [m for m in markers_used_ref if m in present]
                    if len(common) == 0:
                        warnings.warn(
                            f"Dropping sample {os.path.basename(p)} because it shares no common markers."
                        )
                        continue

                    warnings.warn(
                        f"Marker mismatch in {os.path.basename(p)}. "
                        f"Aligning to common markers (n={len(common)})."
                    )

                    # Build emb aligned to common markers for this sample
                    # Reload matrix for present markers and compute statistics only for 'common'
                    adata_tmp = ad.read_h5ad(p)
                    Xtmp = select_matrix(adata_tmp, cfg.use_layer)
                    idx_tmp, present_tmp, _ = get_marker_indices(adata_tmp, common)
                    Xtmp = Xtmp[:, idx_tmp]
                    if cfg.apply_arcsinh:
                        Xtmp = np.arcsinh(Xtmp / float(cfg.arcsinh_cofactor)).astype(np.float32)
                    Xtmp_sub = subsample_cells(
                        Xtmp, cfg.cells_per_sample, rng, cfg.sample_with_replacement_if_needed
                    )
                    # Compute statistics for each marker in common
                    n_stats = len(stat_funcs)
                    feats_tmp = []
                    for col_idx in range(Xtmp_sub.shape[1]):
                        col_vals = Xtmp_sub[:, col_idx]
                        for _, func in stat_funcs:
                            res = func(col_vals)
                            if isinstance(res, np.ndarray):
                                val = res.astype(np.float32)
                            else:
                                val = np.float32(res)
                            feats_tmp.append(val)
                    emb_aligned = np.array(feats_tmp, dtype=np.float32)

                    # Also shrink reference markers_used_ref and existing embeddings if needed (if common smaller)
                    if common != markers_used_ref:
                        old = markers_used_ref
                        n_stats = len(stat_funcs)
                        # Compute indices of markers to keep in old list
                        keep_marker_indices = [old.index(m) for m in common]
                        # Determine corresponding feature indices to keep
                        keep_feature_indices: List[int] = []
                        for j in keep_marker_indices:
                            start = j * n_stats
                            keep_feature_indices.extend(list(range(start, start + n_stats)))
                        # Shrink all existing embeddings
                        embeddings = [e[keep_feature_indices] for e in embeddings]
                        markers_used_ref = common

                    embeddings.append(emb_aligned)
                    kept_rows.append(i)
                else:
                    embeddings.append(emb)
                    kept_rows.append(i)

        except Exception as e:
            warnings.warn(f"Failed processing {os.path.basename(p)}: {e}. Dropping this sample.")
            continue

    if len(embeddings) < cfg.n_folds:
        raise ValueError(f"Too few usable samples ({len(embeddings)}) for n_folds={cfg.n_folds}.")

    X_all = np.vstack(embeddings)
    y_all = y_all[kept_rows]
    groups_all = groups_all[kept_rows]
    paths_all = paths_all[kept_rows]
    meta_all = matched.iloc[kept_rows].reset_index(drop=True)

    if cfg.verbose:
        print(f"[INFO] Final usable samples: {X_all.shape[0]}")
        print(f"[INFO] Embedding dim (markers used): {X_all.shape[1]} -> {markers_used_ref}")

    # Choose CV splitter
    if HAS_STRATIFIED_GROUP_KFOLD:
        splitter = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.random_seed)
        split_iter = splitter.split(X_all, y_all, groups=groups_all)
        if cfg.verbose:
            print("[INFO] Using StratifiedGroupKFold")
    else:
        splitter = GroupKFold(n_splits=cfg.n_folds)
        split_iter = splitter.split(X_all, y_all, groups=groups_all)
        if cfg.verbose:
            print("[INFO] Using GroupKFold (no stratification available)")

    # Fold loop
    fold_rows = []

    for fold, (train_idx, test_idx) in enumerate(split_iter, start=1):
        X_train, X_test = X_all[train_idx], X_all[test_idx]
        y_train, y_test = y_all[train_idx], y_all[test_idx]

        train_subjects = set(groups_all[train_idx])
        test_subjects = set(groups_all[test_idx])
        leakage = train_subjects.intersection(test_subjects)
        if leakage:
            raise RuntimeError(f"Subject leakage detected in fold {fold}: {sorted(list(leakage))[:5]} ...")

        # Train TabPFN
        clf = TabPFNClassifier(
            device=cfg.device,
        )
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        # predict_proba for AUC (works for binary/multiclass)
        proba = clf.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        # Balanced accuracy (accounts for class imbalance)
        try:
            bacc = balanced_accuracy_score(y_test, y_pred)
        except Exception:
            bacc = np.nan

        # AUC may fail if a fold is missing a class in y_test; handle robustly
        try:
            auc = auc_multiclass_safe(y_test, proba, n_classes=n_classes)
        except Exception as e:
            warnings.warn(f"Fold {fold}: AUC failed ({e}). Setting AUC=nan.")
            auc = np.nan

        cm = confusion_matrix(y_test, y_pred, labels=np.arange(n_classes))

        if cfg.verbose:
            print(f"\n[Fold {fold}]")
            print(f"  Train samples: {len(train_idx)} | Test samples: {len(test_idx)}")
            print(f"  Train subjects: {len(train_subjects)} | Test subjects: {len(test_subjects)}")
            print(f"  Accuracy: {acc:.4f} | Balanced Accuracy: {bacc if np.isfinite(bacc) else np.nan} | AUC: {auc if np.isfinite(auc) else np.nan}")
            # Optional: detailed report
            print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

        # Save confusion matrix
        fold_out_dir = os.path.join(folds_dir, f"fold_{fold:02d}")
        ensure_dir(fold_out_dir)

        if cfg.save_confusion_csv:
            cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
            cm_df.to_csv(os.path.join(fold_out_dir, "confusion_matrix.csv"))

        if cfg.save_confusion_png:
            plot_and_save_confusion(
                cm=cm,
                class_names=class_names,
                out_png=os.path.join(fold_out_dir, "confusion_matrix.png"),
                title=f"Fold {fold} Confusion Matrix"
            )

        fold_rows.append({
            "fold": fold,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "n_train_subjects": len(train_subjects),
            "n_test_subjects": len(test_subjects),
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "auc": auc,
        })

    # Summarize results
    results_df = pd.DataFrame(fold_rows)

    # Aggregate stats
    metric_cols = ["accuracy", "balanced_accuracy", "auc"]
    summary = {}
    for m in metric_cols:
        vals = results_df[m].values.astype(float)
        summary[f"{m}_mean"] = np.nanmean(vals)
        summary[f"{m}_std"]  = np.nanstd(vals, ddof=1) if np.sum(np.isfinite(vals)) > 1 else np.nan
        summary[f"{m}_var"]  = np.nanvar(vals, ddof=1) if np.sum(np.isfinite(vals)) > 1 else np.nan

    summary_df = pd.DataFrame([summary])

    # Save CSVs
    results_csv = os.path.join(cfg.output_dir, "cv_results_per_fold.csv")
    summary_csv = os.path.join(cfg.output_dir, "cv_results_summary.csv")

    results_df.to_csv(results_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    if cfg.verbose:
        print("\n[RESULTS] Per-fold:")
        print(results_df)
        print("\n[RESULTS] Summary (mean/std/var):")
        print(summary_df)
        print(f"\nSaved:\n  {results_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main(CFG)
