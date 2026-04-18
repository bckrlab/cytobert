import os
import json
import numpy as np
import pandas as pd
from fcsparser import parse

# -----------------------------
# Config
# -----------------------------
COFACTOR = 5.0
CELL_SAMPLE_RATIO = 0.1  # e.g. 10%

STUDY_DIR = "/mnt/scratch/gn2301/Immport/SDY1733"
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/runs/global"
OUT_DIR = os.path.join(RUN_DIR, "parquet")

PNN_TO_PNS_JSON = os.path.join(RUN_DIR, "pnn_to_pns.json")
PNS_TO_ID_JSON = os.path.join(RUN_DIR, "marker_vocab.json")

os.makedirs(OUT_DIR, exist_ok=True)

assert 0 < CELL_SAMPLE_RATIO <= 1.0


def arcsinh_transform(x: np.ndarray) -> np.ndarray:
    return np.arcsinh(x / COFACTOR)


def main():
    # -----------------------------
    # Load mappings
    # -----------------------------
    with open(PNN_TO_PNS_JSON, "r") as f:
        pnn_to_pns = json.load(f)

    with open(PNS_TO_ID_JSON, "r") as f:
        pns_to_id = json.load(f)

    fcs_files = sorted(
        f for f in os.listdir(STUDY_DIR) if f.endswith(".fcs")
    )

    for fname in fcs_files:
        fcs_path = os.path.join(STUDY_DIR, fname)
        print(f"\n[INFO] Processing {fname}")

        meta, data = parse(
            fcs_path,
            reformat_meta=True,
            channel_naming="$PnN"
        )

        ch = meta["_channels_"]

        # -----------------------------
        # Select channels
        # -----------------------------
        selected_pnns = []
        selected_marker_ids = []

        for idx in ch.index:
            pnn = str(ch.loc[idx]["$PnN"])
            if pnn not in pnn_to_pns:
                continue

            pns = pnn_to_pns[pnn]
            if pns not in pns_to_id:
                continue

            selected_pnns.append(pnn)
            selected_marker_ids.append(pns_to_id[pns])

        if not selected_pnns:
            print("[WARN] No selected markers — skipping")
            continue

        # -----------------------------
        # Extract + transform
        # -----------------------------
        expr = arcsinh_transform(
            data[selected_pnns].values.astype(np.float32)
        )

        assert expr.shape[1] == len(selected_marker_ids)

        # -----------------------------
        # Cell sampling
        # -----------------------------
        n_cells_total = expr.shape[0]
        n_sample = max(1, int(n_cells_total * CELL_SAMPLE_RATIO))

        sample_idx = np.random.choice(
            n_cells_total,
            size=n_sample,
            replace=False
        )

        expr = expr[sample_idx]
        n_cells = expr.shape[0]

        # -----------------------------
        # Build dataframe
        # -----------------------------
        df_out = pd.DataFrame({
            "cell_id": np.arange(n_cells, dtype=np.int64),
            "marker_ids": [selected_marker_ids] * n_cells,
            "expr_values": expr.tolist(),
        })

        out_path = os.path.join(
            OUT_DIR, fname.replace(".fcs", ".parquet")
        )
        df_out.to_parquet(out_path, index=False)

        print(
            f"[OK] Saved {out_path} "
            f"({n_cells}/{n_cells_total} cells, "
            f"{len(selected_marker_ids)} markers)"
        )

    print("\n[DONE] All FCS files processed")


if __name__ == "__main__":
    main()
