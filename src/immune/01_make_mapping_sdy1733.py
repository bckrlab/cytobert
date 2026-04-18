import os
import re
import json
import glob
import pandas as pd
from fcsparser import parse
from typing import Optional

# ----------------------------
# 1) Rules: what to drop
# ----------------------------
DROP_PNS_PATTERNS = [
    r"barcode",         # e.g., 103_barcode
    r"\bDNA\b",          # DNA1/DNA2
    r"cisplatin",
]

DROP_PNN_COLUMNS = {
    "Time", "Event_length", "Center", "Offset", "Width", "Residual"
}

# If PnS has ONLY isotope number (e.g., "102Pd"), treat as technical
ISOTOPE_ONLY_RE = re.compile(r"^\d+[A-Za-z]+$")

# ----------------------------
# 2) Marker extraction from PnS
# ----------------------------
def extract_marker_from_pns(pns: str) -> Optional[str]:
    """
    Convert strings like:
      '115In_CD3' -> 'CD3'
      '89Y_CD45'  -> 'CD45'
      '150Nd_Lag_3' -> 'Lag_3'
      '142Nd_CD19_TCRd' -> 'CD19_TCRd' (ambiguous; handled later)
    Returns marker string or None if no marker.
    """
    if pns is None:
        return None
    pns = str(pns).strip()
    if pns == "" or ISOTOPE_ONLY_RE.match(pns):
        return None

    # Typical format: "<isotope>_<name>"
    if "_" in pns:
        return pns.split("_", 1)[1]  # keep everything after first underscore
    return None


def standardize_marker_name(marker: str) -> Optional[str]:
    """
    Your "strict" standardization can grow here.
    Keep it minimal at first, then iterate.
    """
    m = marker.strip()

    # Normalize common formatting
    m = m.replace("-", "")          # CD-8 -> CD8
    m = m.replace(" ", "")          # "PD 1" -> "PD1"
    m = m.replace(".", "")          # CD45.2 -> CD452
    m = m.replace("__", "_")

    # Make a few known aliases consistent
    alias = {
        "HLA_DR": "HLADR",
        "PD_L1": "PDL1",
        "PD_1": "PD1",
        "IL_7Ra": "IL7Ra",
        "IL_3Ra": "IL3Ra",
        "TCR_Va7.2": "TCRVa7.2",
    }
    return alias.get(m, m)


def should_drop(pnn: str, pns: str, marker: Optional[str]) -> bool:
    if pnn in DROP_PNN_COLUMNS:
        return True
    pns_s = "" if pns is None else str(pns)

    for pat in DROP_PNS_PATTERNS:
        if re.search(pat, pns_s, flags=re.IGNORECASE):
            return True

    # No marker extracted -> drop
    if marker is None:
        return True

    return False


def parse_one_fcs(fcs_path: str) -> pd.DataFrame:
    meta, data = parse(fcs_path, reformat_meta=True, channel_naming="$PnN")

    # Build table using meta['_channels_'] and $P{n}S
    rows = []
    # In your print you started at 3..66; we'll scan all available channels in _channels_
    ch = meta["_channels_"]
    # ch index is often 1..n or 0..n; use its actual index values
    for idx in ch.index:
        pnn = str(ch.loc[idx]["$PnN"])
        # map to $P{n}S : n is idx typically (but careful: your example uses 3..66)
        # robust approach: try meta[f"$P{idx}S"]
        pns = meta.get(f"$P{idx}S", None)
        marker_raw = extract_marker_from_pns(pns)
        marker_std = standardize_marker_name(marker_raw) if marker_raw else None

        drop = should_drop(pnn, pns, marker_std)
        rows.append({
            "file": os.path.basename(fcs_path),
            "pnn": pnn,
            "pns": pns,
            "marker_raw": marker_raw,
            "marker_std": marker_std,
            "keep": (not drop),
        })

    df = pd.DataFrame(rows)

    # Add some useful flags
    df["ambiguous_multi_marker"] = df["keep"] & df["marker_std"].fillna("").str.contains("_")
    return df


def main():
    study_dir = "/mnt/scratch/gn2301/Immport/SDY1733"
    out_dir = "/workspaces/2025_syed_qadri/src/immune/runs/SDY1733"
    os.makedirs(out_dir, exist_ok=True)

    fcs_files = sorted(glob.glob(os.path.join(study_dir, "*.fcs")))
    if not fcs_files:
        raise RuntimeError(f"No .fcs found in {study_dir}")

    all_maps = []
    for fp in fcs_files:
        try:
            df_map = parse_one_fcs(fp)
            all_maps.append(df_map)
        except Exception as e:
            print(f"[WARN] failed {fp}: {e}")

    mapping = pd.concat(all_maps, ignore_index=True)

    # Save complete mapping
    mapping_csv = os.path.join(out_dir, "SDY1733_mapping.csv")
    mapping.to_csv(mapping_csv, index=False)
    print(f"[OK] wrote {mapping_csv} with {len(mapping)} rows")

    # Build a marker vocab from KEEP markers
    kept_markers = sorted(set(mapping.loc[mapping["keep"], "marker_std"].dropna().tolist()))
    marker_vocab = {m: i for i, m in enumerate(kept_markers)}

    vocab_json = os.path.join(out_dir, "marker_vocab.json")
    with open(vocab_json, "w") as f:
        json.dump(marker_vocab, f, indent=2)
    print(f"[OK] wrote {vocab_json} with {len(marker_vocab)} markers")

    # Ambiguity report (multi-marker names like CD19_TCRd)
    amb = mapping.loc[mapping["ambiguous_multi_marker"], ["file", "pnn", "pns", "marker_std"]].drop_duplicates()
    amb_csv = os.path.join(out_dir, "ambiguous_markers.csv")
    amb.to_csv(amb_csv, index=False)
    print(f"[OK] wrote {amb_csv} ({len(amb)} ambiguous entries)")

    # Also show quick summary
    print("\nSummary:")
    print("  files parsed:", mapping["file"].nunique())
    print("  keep channels:", int(mapping["keep"].sum()))
    print("  unique kept markers:", len(marker_vocab))
    print("  ambiguous kept markers:", amb["marker_std"].nunique())


if __name__ == "__main__":
    main()
