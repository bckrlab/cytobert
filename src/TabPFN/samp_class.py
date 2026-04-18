import os
import numpy as np
import pandas as pd
import anndata as ad

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from tabpfn import TabPFNClassifier

data_dir = "/mnt/scratch/gn2301/cyto_fm/cytof/prince/anndata"

X_samples = []
y_samples = []
sample_ids = []

for fname in sorted(os.listdir(data_dir)):
    if not fname.endswith(".h5ad"):
        continue

    adata = ad.read_h5ad(os.path.join(data_dir, fname))

    # Use normalized expression
    X_cells = adata.layers["X_normed"]  # shape: (cells, markers)
    # X_cells = np.arcsinh(X_cells / 5.0)
    # Mean aggregation (cells → sample)
    X_mean = X_cells.mean(axis=0)        # shape: (markers,)

    # Sample-level label (same for all cells)
    y_label = adata.obs["sample_label"].iloc[0]
    sample_id = adata.obs["sample_id"].iloc[0]

    X_samples.append(X_mean)
    y_samples.append(y_label)
    sample_ids.append(sample_id)

X = np.vstack(X_samples)    # shape: (n_samples, n_markers)
y = np.array(y_samples)     # shape: (n_samples,)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Number of samples:", len(y))
print("Class balance:", np.bincount(y))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

clf = TabPFNClassifier()
clf.fit(X_train, y_train)

# Probabilities (for ROC AUC)
y_prob = clf.predict_proba(X_test)[:, 1]
y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))
