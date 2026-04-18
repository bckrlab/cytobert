# import argparse
# import os
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--metrics_csv", required=True)
#     ap.add_argument("--pred_npz", required=True)
#     ap.add_argument("--out_dir", required=True)
#     args = ap.parse_args()

#     os.makedirs(args.out_dir, exist_ok=True)

#     # -------- Loss / accuracy curves --------
#     df = pd.read_csv(args.metrics_csv)

#     plt.figure()
#     plt.plot(df["epoch"], df["train_loss"], label="Train loss")
#     plt.xlabel("Epoch")
#     plt.ylabel("Loss")
#     plt.title("Fine-tuning Loss")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(os.path.join(args.out_dir, "finetune_loss.png"))
#     plt.close()

#     plt.figure()
#     plt.plot(df["epoch"], df["val_acc"], label="Val accuracy")
#     plt.xlabel("Epoch")
#     plt.ylabel("Accuracy")
#     plt.title("Fine-tuning Validation Accuracy")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(os.path.join(args.out_dir, "finetune_accuracy.png"))
#     plt.close()

#     # -------- Confusion matrix --------
#     data = np.load(args.pred_npz, allow_pickle=True)
#     labels = data["labels"]
#     preds = data["preds"]
#     class_names = data["class_names"]

#     cm = confusion_matrix(labels, preds)
#     disp = ConfusionMatrixDisplay(cm, display_labels=class_names)

#     plt.figure(figsize=(6, 6))
#     disp.plot(cmap="Blues", values_format="d")
#     plt.title("Sample-wise Confusion Matrix")
#     plt.tight_layout()
#     plt.savefig(os.path.join(args.out_dir, "confusion_matrix.png"))
#     plt.close()

#     print("[DONE] Fine-tuning plots saved")


# if __name__ == "__main__":
#     main()

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# -----------------------------
# Global plot style (paper-like)
# -----------------------------
plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_csv", required=True)
    ap.add_argument("--pred_npz", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # =============================
    # Loss curve
    # =============================
    df = pd.read_csv(args.metrics_csv)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(df["epoch"], df["train_loss"], lw=2, label="Train loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Fine-tuning Loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "finetune_loss.png"))
    plt.close(fig)

    # =============================
    # Validation accuracy curve
    # =============================
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(df["epoch"], df["val_acc"], lw=2, label="Validation accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Validation Accuracy")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "finetune_accuracy.png"))
    plt.close(fig)

    # =============================
    # Confusion matrix
    # =============================
    data = np.load(args.pred_npz, allow_pickle=True)
    labels = data["labels"]
    preds = data["preds"]
    class_names = data["class_names"]

    cm = confusion_matrix(labels, preds)

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    # Improve label readability
    ax.set_title("Sample-wise Confusion Matrix", pad=12)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "confusion_matrix.png"))
    plt.close(fig)

    # =============================
    # Normalized confusion matrix
    # =============================
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(cm_norm, display_labels=class_names)
    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format=".2f",
        colorbar=True,
    )

    ax.set_title("Normalized Confusion Matrix", pad=12)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "confusion_matrix_normalized.png"))
    plt.close(fig)

    print("[DONE] High-quality fine-tuning plots saved")


if __name__ == "__main__":
    main()
