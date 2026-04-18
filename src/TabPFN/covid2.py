import numpy as np
import pandas as pd

from fcsparser import parse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from tabpfn import TabPFNClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


# -------------------------
# Configuration
# -------------------------
FCS_PATH = "/workspaces/2025_syed_qadri/data_download/data/cymae/994567_Normalized.fcs"
LABEL_MAP_PATH = "/mnt/scratch/gn2301/CyMAE/Acute2020/_FilterValuesToNames.csv"

COFACTOR = 5.0
TOP_K_CLASSES = 10          # TabPFN hard limit
N_SAMPLE_CELLS = 2000       # adjust if needed
TEST_SIZE = 0.30
RANDOM_STATE = 42


# -------------------------
# Helper: define non-biological labels
# -------------------------
def is_real_celltype(name: str) -> bool:
    """
    Returns True if this label corresponds to a real biological cell type.
    """
    if name is None:
        return False

    name = name.strip()

    # Explicit exclusions
    if name == "NA":
        return False
    if name.startswith("Cleanup"):
        return False
    if name in {
        "Beads",
        "Ir",
        "CD45",
        "Mononuclear",
    }:
        return False
    if name.startswith("Total"):
        return False

    # Otherwise, treat as real immune population
    return True


def main():
    # -------------------------
    # Load FCS
    # -------------------------
    meta, data = parse(
        FCS_PATH,
        reformat_meta=True,
        channel_naming="$PnN"
    )
    print("Loaded FCS shape:", data.shape)

    # -------------------------
    # Load label mapping
    # -------------------------
    label_df = pd.read_csv(
        LABEL_MAP_PATH,
        header=None,
        names=["code", "celltype"]
    )
    code_to_name = dict(zip(label_df.code, label_df.celltype))

    # -------------------------
    # Map OmiqFilter → cell type names
    # -------------------------
    y_codes = data["OmiqFilter"].astype(int)
    y_names = y_codes.map(code_to_name)

    # Keep only real biological cell types
    keep_mask = y_names.apply(is_real_celltype)
    data = data.loc[keep_mask].reset_index(drop=True)
    y_names = y_names.loc[keep_mask].reset_index(drop=True)

    print("\nRemaining biological cell types (before top-K):")
    print(y_names.value_counts())

    # -------------------------
    # Select biologically meaningful marker channels
    # -------------------------
    channels_df = meta["_channels_"]

    pnN_to_pnS = dict(
        zip(channels_df["$PnN"].astype(str), channels_df["$PnS"].astype(str))
    )

    non_bio_substrings = [
        "Time",
        "Event_length",
        "Bead",
        "DNA",
        "Center",
        "Offset",
        "Width",
        "Residual",
        "Live_Dead",
    ]

    feature_cols = []
    for col in data.columns:
        if col not in pnN_to_pnS:
            continue
        meaning = pnN_to_pnS[col]
        if any(s in meaning for s in non_bio_substrings):
            continue
        if col == "OmiqFilter":
            continue
        feature_cols.append(col)

    print("\nNumber of biological marker channels:", len(feature_cols))

    # -------------------------
    # Build feature matrix
    # -------------------------
    X = data[feature_cols].values
    X = np.arcsinh(X / COFACTOR)

    # -------------------------
    # Restrict to top-K most frequent real cell types
    # -------------------------
    counts = y_names.value_counts()
    top_classes = counts.head(TOP_K_CLASSES).index

    mask = y_names.isin(top_classes)
    X = X[mask.values]
    y_names = y_names.loc[mask].reset_index(drop=True)

    print("\nCell types used for training:")
    print(y_names.value_counts())

    # -------------------------
    # Encode labels
    # -------------------------
    le = LabelEncoder()
    y = le.fit_transform(y_names.values)

    print("\nFinal classes:", list(le.classes_))

    # -------------------------
    # Optional subsampling
    # -------------------------
    if N_SAMPLE_CELLS is not None and X.shape[0] > N_SAMPLE_CELLS:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(X.shape[0], size=N_SAMPLE_CELLS, replace=False)
        X = X[idx]
        y = y[idx]

    print("\nFinal X shape:", X.shape)
    print("Final y shape:", y.shape)

    # -------------------------
    # Train / test split
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # -------------------------
    # TabPFN
    # -------------------------
    clf = TabPFNClassifier()
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=le.inverse_transform(np.unique(y_test)),
            digits=3
        )
    )
    # Confusion matrix (raw counts)
    cm = confusion_matrix(y_test, y_pred)

    # Normalize by true class (row-wise)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    class_names = le.inverse_transform(np.unique(y_test))

    # Build annotations: proportion + count
    annot = np.empty_like(cm_norm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm_norm[i, j]:.2f}\n({cm[i, j]})"

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Proportion of true class"}
    )

    plt.xlabel("Predicted cell type", fontsize=12)
    plt.ylabel("True cell type", fontsize=12)
    plt.title("Confusion Matrix – CyTOF Cell Type Annotation (TabPFN)\nNormalized with Cell Counts", fontsize=14)

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig("./confusion_matrix_tabpfn_covid.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
