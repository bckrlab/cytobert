import os
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc,
    balanced_accuracy_score,
)

import matplotlib.pyplot as plt
import copy
from collections import defaultdict, Counter
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict, Counter
import pandas as pd



def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int,
    fold: int,
    log_dir: str,
    label_names: List[str],
    model_name: str,
) -> Tuple[float, Dict[int, float]]:

    y_pred = y_prob.argmax(axis=1)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    conf = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    plt.figure(figsize=(6, 5))
    im = plt.imshow(conf, interpolation="nearest", cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix - Fold {fold}")
    plt.colorbar(im, fraction=0.046, pad=0.04)

    tick_marks = np.arange(n_classes)
    plt.xticks(tick_marks, label_names, rotation=45, ha="right")
    plt.yticks(tick_marks, label_names)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()

    conf_path = os.path.join(log_dir, f"{model_name}_confusion_matrix_fold_{fold}.png")
    plt.savefig(conf_path, dpi=300)
    plt.close()

    roc_auc = {}

    plt.figure(figsize=(6, 5))

    for c in range(n_classes):
        y_true_binary = (y_true == c).astype(int)

        if np.sum(y_true_binary) == 0 or np.sum(1 - y_true_binary) == 0:
            roc_auc[c] = float("nan")
            continue

        fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, c])
        roc_auc[c] = auc(fpr, tpr)

        plt.plot(fpr, tpr, label=f"{label_names[c]} AUC={roc_auc[c]:.2f}")

    if any(np.isfinite(list(roc_auc.values()))):
        plt.plot([0, 1], [0, 1], "k--", lw=0.8)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{model_name} ROC Curves - Fold {fold}")
        plt.legend(loc="lower right", fontsize=8)
        plt.tight_layout()

        roc_path = os.path.join(log_dir, f"{model_name}_roc_curves_fold_{fold}.png")
        plt.savefig(roc_path, dpi=300)

    plt.close()

    return bal_acc, roc_auc

def build_file_and_subject_tables(dataset):
    """
    Build one row per unique .h5ad file and one row per unique subject.
    """

    file_rows = {}

    for s in dataset.samples:
        key = s["file_name"]

        if key not in file_rows:
            file_rows[key] = {
                "file_name": s["file_name"],
                "path": s["path"],
                "subject": s.get("subject") if s.get("subject") is not None else s["file_name"],
                "label_id": s["label_id"],
            }

    file_df = pd.DataFrame(list(file_rows.values()))

    subject_df = (
        file_df[["subject", "label_id"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Safety check: one subject should not have multiple labels
    check = subject_df.groupby("subject")["label_id"].nunique()
    bad_subjects = check[check > 1]

    if len(bad_subjects) > 0:
        raise ValueError(
            f"Some subjects have multiple labels: {bad_subjects.index.tolist()}"
        )

    return file_df, subject_df


def split_subjects_stratified(subject_df, fold, n_splits=3, val_frac=0.2, seed=42):
    """
    Split subjects into train, validation, and test.

    Test split is stratified by subject labels.
    Validation is also selected at subject level from train+val.
    """

    y = subject_df["label_id"].values

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    splits = list(skf.split(np.zeros(len(subject_df)), y))

    train_val_subject_idx, test_subject_idx = splits[fold]

    train_val_df = subject_df.iloc[train_val_subject_idx].reset_index(drop=True)
    test_df = subject_df.iloc[test_subject_idx].reset_index(drop=True)

    rng = np.random.RandomState(seed + fold + 1000)

    train_subjects = []
    val_subjects = []

    for label_id, group in train_val_df.groupby("label_id"):
        subjects = group["subject"].tolist()
        rng.shuffle(subjects)

        if len(subjects) <= 1:
            # If only one subject exists, keep it in train.
            n_val = 0
        else:
            n_val = max(1, int(round(len(subjects) * val_frac)))
            n_val = min(n_val, len(subjects) - 1)

        val_subjects.extend(subjects[:n_val])
        train_subjects.extend(subjects[n_val:])

    test_subjects = test_df["subject"].tolist()

    return train_subjects, val_subjects, test_subjects


def oversample_subjects_per_class(train_subjects, subject_df, seed=0):
    """
    Oversample training subjects so that each class has the same number
    of subject occurrences.
    """

    rng = np.random.RandomState(seed)

    subject_to_label = dict(
        zip(subject_df["subject"], subject_df["label_id"])
    )

    label_to_subjects = defaultdict(list)

    for subject in train_subjects:
        label_id = subject_to_label[subject]
        label_to_subjects[label_id].append(subject)

    max_subjects = max(len(v) for v in label_to_subjects.values())

    balanced_subjects = []

    for label_id, subjects in label_to_subjects.items():
        balanced_subjects.extend(subjects)

        n_needed = max_subjects - len(subjects)

        if n_needed > 0:
            extra_subjects = rng.choice(
                subjects,
                size=n_needed,
                replace=True,
            ).tolist()

            balanced_subjects.extend(extra_subjects)

    rng.shuffle(balanced_subjects)

    return balanced_subjects


def sample_equal_files_per_subject(
    selected_subjects,
    file_df,
    files_per_subject=None,
    seed=0,
):
    """
    For every selected subject occurrence, sample the same number of files.

    This prevents subjects with many .h5ad files from dominating training.
    """

    rng = np.random.RandomState(seed)

    subject_to_files = {
        subject: group.to_dict("records")
        for subject, group in file_df.groupby("subject")
    }

    if files_per_subject is None:
        file_counts = [len(subject_to_files[s]) for s in set(selected_subjects)]
        files_per_subject = int(np.median(file_counts))
        files_per_subject = max(1, files_per_subject)

    selected_file_rows = []

    for subject in selected_subjects:
        files = subject_to_files[subject]

        chosen = rng.choice(
            len(files),
            size=files_per_subject,
            replace=len(files) < files_per_subject,
        )

        for i in chosen:
            selected_file_rows.append(files[int(i)].copy())

    return selected_file_rows, files_per_subject


def files_to_dataset(
    base_dataset,
    file_rows,
    n_subsamples,
    seed=0,
):
    """
    Convert selected files into a dataset.

    Each file becomes n_subsamples dataset entries.
    Each subsample receives a unique sampling_seed.
    """

    new_dataset = copy.copy(base_dataset)
    new_samples = []

    counter = 0

    for file_row in file_rows:
        for subsample_id in range(n_subsamples):
            s = file_row.copy()
            s["subsample_id"] = subsample_id

            s["sampling_seed"] = (seed * 1_000_000 + counter) % (2**32 - 1)

            new_samples.append(s)
            counter += 1

    new_dataset.samples = new_samples

    return new_dataset


# def make_subject_file_split_datasets(
#     discrete_ds,
#     continuous_ds,
#     file_df,
#     subject_df,
#     train_subjects,
#     val_subjects,
#     test_subjects,
#     n_subsamples,
#     oversample_minority=True,
#     files_per_subject=None,
#     seed=0,
# ):
#     """
#     Create train/val/test datasets after subject-level splitting.

#     Oversampling is applied only to training.
#     """

#     if oversample_minority:
#         selected_train_subjects = oversample_subjects_per_class(
#             train_subjects,
#             subject_df,
#             seed=seed,
#         )
#     else:
#         selected_train_subjects = train_subjects

#     train_file_rows, used_files_per_subject = sample_equal_files_per_subject(
#         selected_train_subjects,
#         file_df,
#         files_per_subject=files_per_subject,
#         seed=seed,
#     )

#     val_file_rows = (
#         file_df[file_df["subject"].isin(val_subjects)]
#         .to_dict("records")
#     )

#     test_file_rows = (
#         file_df[file_df["subject"].isin(test_subjects)]
#         .to_dict("records")
#     )

#     train_ds_discrete = files_to_dataset(
#         discrete_ds,
#         train_file_rows,
#         n_subsamples=n_subsamples,
#         seed=seed,
#     )

#     train_ds_cont = files_to_dataset(
#         continuous_ds,
#         train_file_rows,
#         n_subsamples=n_subsamples,
#         seed=seed,
#     )

#     val_ds_discrete = files_to_dataset(
#         discrete_ds,
#         val_file_rows,
#         n_subsamples=n_subsamples,
#         seed=seed + 10_000,
#     )

#     val_ds_cont = files_to_dataset(
#         continuous_ds,
#         val_file_rows,
#         n_subsamples=n_subsamples,
#         seed=seed + 10_000,
#     )

#     test_ds_discrete = files_to_dataset(
#         discrete_ds,
#         test_file_rows,
#         n_subsamples=n_subsamples,
#         seed=seed + 20_000,
#     )

#     test_ds_cont = files_to_dataset(
#         continuous_ds,
#         test_file_rows,
#         n_subsamples=n_subsamples,
#         seed=seed + 20_000,
#     )

#     return (
#         train_ds_discrete,
#         val_ds_discrete,
#         test_ds_discrete,
#         train_ds_cont,
#         val_ds_cont,
#         test_ds_cont,
#         used_files_per_subject,
#     )

def make_subject_file_split_datasets(
    discrete_ds,
    continuous_ds,
    file_df,
    subject_df,
    train_subjects,
    val_subjects,
    test_subjects,
    n_subsamples,
    oversample_minority=True,
    seed=0,
):
    """
    Create train/val/test datasets after subject-level splitting.

    Training uses all files from train subjects.
    If oversampling is enabled, training files are balanced per class.
    Validation and test remain untouched.
    """

    train_file_rows = (
        file_df[file_df["subject"].isin(train_subjects)]
        .to_dict("records")
    )

    val_file_rows = (
        file_df[file_df["subject"].isin(val_subjects)]
        .to_dict("records")
    )

    test_file_rows = (
        file_df[file_df["subject"].isin(test_subjects)]
        .to_dict("records")
    )

    train_file_rows_before_oversampling = [r.copy() for r in train_file_rows]

    if oversample_minority:
        train_file_rows = oversample_files_per_class(
            train_file_rows,
            seed=seed,
        )

    train_ds_discrete = files_to_dataset(
        discrete_ds,
        train_file_rows,
        n_subsamples=n_subsamples,
        seed=seed,
    )

    train_ds_cont = files_to_dataset(
        continuous_ds,
        train_file_rows,
        n_subsamples=n_subsamples,
        seed=seed,
    )

    train_ds_before_over_discrete = files_to_dataset(
        discrete_ds,
        train_file_rows_before_oversampling,
        n_subsamples=n_subsamples,
        seed=seed + 5_000,
    )

    val_ds_discrete = files_to_dataset(
        discrete_ds,
        val_file_rows,
        n_subsamples=n_subsamples,
        seed=seed + 10_000,
    )

    val_ds_cont = files_to_dataset(
        continuous_ds,
        val_file_rows,
        n_subsamples=n_subsamples,
        seed=seed + 10_000,
    )

    test_ds_discrete = files_to_dataset(
        discrete_ds,
        test_file_rows,
        n_subsamples=n_subsamples,
        seed=seed + 20_000,
    )

    test_ds_cont = files_to_dataset(
        continuous_ds,
        test_file_rows,
        n_subsamples=n_subsamples,
        seed=seed + 20_000,
    )

    return (
        train_ds_discrete,
        val_ds_discrete,
        test_ds_discrete,
        train_ds_cont,
        val_ds_cont,
        test_ds_cont,
        train_ds_before_over_discrete,
    )


def oversample_files_per_class(file_rows, seed=0):
    """
    Oversample file rows so each class has the same number of files.
    """

    rng = np.random.RandomState(seed)

    label_to_files = defaultdict(list)

    for row in file_rows:
        label_to_files[row["label_id"]].append(row)

    max_files = max(len(v) for v in label_to_files.values())

    balanced_rows = []

    for label_id, rows in label_to_files.items():
        balanced_rows.extend([r.copy() for r in rows])

        n_needed = max_files - len(rows)

        if n_needed > 0:
            extra_idx = rng.choice(len(rows), size=n_needed, replace=True)

            for i in extra_idx:
                balanced_rows.append(rows[int(i)].copy())

    rng.shuffle(balanced_rows)

    return balanced_rows

def summarize_dataset_table(
    name,
    original_dataset,
    current_dataset,
    label_names,
):
    """
    Summarize:
    - subjects
    - files
    - subsamples before oversampling
    - subsamples after oversampling
    """

    rows = []

    for label_id, label_name in enumerate(label_names):

        # -------------------------
        # Current dataset
        # -------------------------
        current_samples = [
            s for s in current_dataset.samples
            if s["label_id"] == label_id
        ]

        current_subjects = set(
            s.get("subject") if s.get("subject") is not None else s["file_name"]
            for s in current_samples
        )

        current_files = set(
            s["file_name"]
            for s in current_samples
        )

        # -------------------------
        # Original dataset
        # -------------------------
        original_samples = [
            s for s in original_dataset.samples
            if s["label_id"] == label_id
        ]

        rows.append({
            "Split": name,
            "Class": label_name,
            "Subjects": len(current_subjects),
            "Files": len(current_files),
            "Subsamples": len(original_samples),
            "Subsamples after oversampling": len(current_samples),
        })

    return pd.DataFrame(rows)


def show_all_split_summaries(
    full_ds,
    train_ds_before_oversampling,
    train_ds_after_oversampling,
    val_ds,
    test_ds,
    label_names,
):

    df = pd.concat(
        [
            summarize_dataset_table(
                "Full",
                full_ds,
                full_ds,
                label_names,
            ),

            summarize_dataset_table(
                "Train",
                train_ds_before_oversampling,
                train_ds_after_oversampling,
                label_names,
            ),

            summarize_dataset_table(
                "Validation",
                val_ds,
                val_ds,
                label_names,
            ),

            summarize_dataset_table(
                "Test",
                test_ds,
                test_ds,
                label_names,
            ),
        ],
        ignore_index=True,
    )

    print(df.to_string(index=False))

    return df