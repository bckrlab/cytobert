import argparse
import pandas as pd
import matplotlib.pyplot as plt
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.metrics_csv)

    # -------- Loss plot --------
    plt.figure()
    plt.plot(df["epoch"], df["train_loss"], label="Train")
    plt.plot(df["epoch"], df["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Pretraining Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "pretrain_loss.png"))
    plt.close()

    # -------- Accuracy plot --------
    plt.figure()
    plt.plot(df["epoch"], df["train_acc"], label="Train")
    plt.plot(df["epoch"], df["val_acc"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Pretraining Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "pretrain_accuracy.png"))
    plt.close()

    print("[DONE] Pretraining plots saved")


if __name__ == "__main__":
    main()
