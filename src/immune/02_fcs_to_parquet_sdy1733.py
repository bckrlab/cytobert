import os
import json
import numpy as np
import pandas as pd
from fcsparser import parse

COFACTOR = 5.0

STUDY_DIR = "/mnt/scratch/gn2301/Immport/SDY1733"
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/runs/SDY1733"
OUT_DIR = os.path.join(RUN_DIR, "parquet")

os.makedirs(OUT_DIR, exist_ok=True)


def arcsinh_transform(x: np.ndarray) -> np.ndarray:
    return np.arcsinh(x / COFACTOR)


def main():
    # -----------------------------
    # Load marker vocab
    # -----------------------------
    vocab_path = os.path.join(RUN_DIR, "marker_vocab.json")
    with open(vocab_path, "r") as f:
        marker_vocab = json.load(f)

    # Fixed global marker order
    marker_names = sorted(marker_vocab.keys())
    marker_ids = [marker_vocab[m] for m in marker_names]

    print(f"[INFO] Using {len(marker_names)} markers")
    print("[INFO] Marker order:", marker_names)

    fcs_files = sorted(
        [f for f in os.listdir(STUDY_DIR) if f.endswith(".fcs")]
    )

    for fname in fcs_files:
        fcs_path = os.path.join(STUDY_DIR, fname)
        print(f"[INFO] Processing {fname}")

        meta, data = parse(
            fcs_path,
            reformat_meta=True,
            channel_naming="$PnN"
        )

        # Build mapping: marker_name -> PnN column
        pnn_to_marker = {}
        ch = meta["_channels_"]
        for idx in ch.index:
            pnn = str(ch.loc[idx]["$PnN"])
            pns = meta.get(f"$P{idx}S", None)
            if pns is None:
                continue
            if "_" in pns:
                marker = pns.split("_", 1)[1]
                marker = marker.replace("-", "").replace(".", "")
                if marker in marker_vocab:
                    pnn_to_marker[marker] = pnn

        n_cells = data.shape[0]

        # Initialize expression matrix (cells × markers)
        expr = np.zeros((n_cells, len(marker_names)), dtype=np.float32)

        for j, marker in enumerate(marker_names):
            if marker in pnn_to_marker:
                raw_vals = data[pnn_to_marker[marker]].values
                expr[:, j] = arcsinh_transform(raw_vals)
            else:
                # marker missing in this file → keep zeros
                pass

        # Build output dataframe
        df_out = pd.DataFrame({
            "cell_id": np.arange(n_cells),
            "marker_ids": [marker_ids] * n_cells,
            "expr_values": expr.tolist(),
        })

        out_path = os.path.join(
            OUT_DIR, fname.replace(".fcs", ".parquet")
        )
        df_out.to_parquet(out_path, index=False)

        print(f"[OK] Saved {out_path} ({n_cells} cells)")

    print("[DONE] All FCS files processed")


if __name__ == "__main__":
    main()
