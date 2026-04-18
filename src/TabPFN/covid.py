import numpy as np
import pandas as pd

from fcsparser import parse  # make sure you have fcsparser installed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from tabpfn import TabPFNClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def main():
    # -------------------------
    # Paths
    # -------------------------
    fcs_path = "/workspaces/2025_syed_qadri/data_download/data/cymae/994567_Normalized.fcs"
    map_csv_path = "/mnt/scratch/gn2301/CyMAE/Acute2020/_FilterValuesToNames.csv"

    # -------------------------
    # Hyperparameters
    # -------------------------
    cofactor = 5.0          # arcsinh cofactor (CyTOF standard)
    top_k_classes = 10      # TabPFN supports <= 10 classes
    n_sample_cells = 2000   # set to None to use all available cells after filtering
    test_size = 0.30
    seed = 42

    # -------------------------
    # Load FCS
    # -------------------------
    meta, data = parse(fcs_path, reformat_meta=True, channel_naming="$PnN")
    print("Loaded data shape:", data.shape)

    # -------------------------
    # Load label mapping: OmiqFilter code -> cell type name
    # CSV format: code,name
    # -------------------------
    label_map = pd.read_csv(map_csv_path, header=None, names=["code", "celltype"])
    code_to_name = dict(zip(label_map["code"], label_map["celltype"]))

    # -------------------------
    # Curate biologically meaningful markers using your meta ($PnS list)
    # We will keep ONLY immune markers, and remove:
    # - Time/Event_length
    # - Beads
    # - DNA channels
    # - instrument/technical channels: Center/Offset/Width/Residual
    # - label column OmiqFilter
    # -------------------------
    # From your channel table: the data columns are the $PnN names (e.g., Y89Di, Nd145Di, ...)
    # We'll select based on $PnS meaning.

    # Technical / non-marker channels to drop by $PnS meaning
    non_bio_substrings = [
        "Time",
        "Event_length",
        "Bead",
        "DNA",
        "Center",
        "Offset",
        "Width",
        "Residual",
        "Live_Dead",  # gating/viability: you may keep it if you want; default drop for "markers only"
        "OmiqFilter",
    ]

    # Build mapping from $PnN -> $PnS so we can decide what to keep
    # meta["_channels_"] is a DataFrame indexed by channel number with columns including $PnN and $PnS
    channels_df = meta["_channels_"].copy()

    # Some parsers store column names differently; be defensive
    # Expect columns: '$PnN' (name), '$PnS' (stain/meaning)
    if "$PnN" not in channels_df.columns or "$PnS" not in channels_df.columns:
        raise RuntimeError("Expected meta['_channels_'] to contain columns '$PnN' and '$PnS'.")

    pnN = channels_df["$PnN"].astype(str).tolist()
    pnS = channels_df["$PnS"].astype(str).tolist()
    pnN_to_pnS = dict(zip(pnN, pnS))

    # Decide which $PnN columns to keep (biological markers)
    keep_cols = []
    for col in data.columns:
        if col not in pnN_to_pnS:
            # If it's not in the channel map, skip it
            continue
        meaning = pnN_to_pnS[col]

        # Drop label column explicitly
        if col == "OmiqFilter":
            continue

        # Drop anything whose meaning contains any non-bio substring
        if any(s in meaning for s in non_bio_substrings):
            continue

        # Otherwise keep
        keep_cols.append(col)

    # Sanity: show what we kept (with their meanings)
    print("\nKept biological marker channels (PnN -> PnS):")
    for c in keep_cols:
        print(f"  {c:8s} -> {pnN_to_pnS[c]}")
    print("\nNumber of kept marker channels:", len(keep_cols))

    # -------------------------
    # Extract X and y
    # -------------------------
    if "OmiqFilter" not in data.columns:
        raise RuntimeError("Expected 'OmiqFilter' column in FCS data.")

    y_codes = data["OmiqFilter"].astype(int)

    # Map codes to names; drop unknown + NA label (often 0 -> NA)
    y_names = y_codes.map(code_to_name)

    valid = y_names.notna() & (y_names != "NA")
    data = data.loc[valid].reset_index(drop=True)
    y_names = y_names.loc[valid].reset_index(drop=True)

    # Features = kept biological markers
    X_df = data[keep_cols].copy()

    # arcsinh transform (BEFORE anything else)
    X = np.arcsinh(X_df.values / cofactor)

    # -------------------------
    # Restrict to top-K classes (TabPFN limit)
    # -------------------------
    counts = y_names.value_counts()
    top_classes = counts.head(top_k_classes).index

    mask = y_names.isin(top_classes)
    X = X[mask.values]
    y_names = y_names[mask].reset_index(drop=True)

    print("\nClass counts (top classes kept):")
    print(y_names.value_counts())

    # Encode labels to 0..K-1
    le = LabelEncoder()
    y = le.fit_transform(y_names.values)

    print("\nFinal number of classes:", len(le.classes_))
    print("Classes:", list(le.classes_))

    # -------------------------
    # Optional sampling
    # -------------------------
    if n_sample_cells is not None and X.shape[0] > n_sample_cells:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X.shape[0], size=n_sample_cells, replace=False)
        X = X[idx]
        y = y[idx]

    print("\nFinal X shape:", X.shape)
    print("Final y shape:", y.shape)

    # -------------------------
    # Train/test split
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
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
    plt.show()



if __name__ == "__main__":
    main()