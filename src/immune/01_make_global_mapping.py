#!/usr/bin/env python
import argparse
import os
import re
import json
from typing import Optional, Dict, Any, List, Tuple

import pandas as pd
from fcsparser import parse


# ----------------------------
# Marker extraction utilities
# ----------------------------

# Things we almost always want to drop (not biological markers)
DROP_PNS_KEYWORDS = [
    "Time", "Event_length", "Center", "Offset", "Width", "Residual",
    "DNA", "cisplatin", "Viability", "barcode", "Barcode", "bc_",
    "mahalanobis", "separation", "Osmium", "osmium"
]

# If PnN is purely element/isotope style and not a marker, we usually drop unless PnS has a marker
PNN_TECH_PREFIXES = (
    "Pd", "Cd", "In", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Ir", "Pt", "Au", "Bi",
    "Nb", "Ce", "Pr", "Rh", "Ag", "Ta", "Os", "I"
)

# Canonicalization for common variants
CANON_EQUIV = {
    "CD8A": "CD8",
    "CD8a": "CD8",
    "HLA_DR": "HLADR",
    "HLA-DR": "HLADR",
    "PD-1": "PD1",
    "PD1": "PD1",
    "PD_L1": "PDL1",
    "PD-L1": "PDL1",
    "PDL2": "PDL2",
    "TCRGD": "TCRgd",
    "TCR_GD": "TCRgd",
}

# Extract a marker token from PnS. Works for strings like "145Nd_CD4", "170Er_CD3", "209Bi_CD61", "89Y_CD45", etc.
# Also handles "143Nd_CD123" and similar. If no obvious marker exists, returns None.
MARKER_RE = re.compile(r"(?:^|[_\-\s])([A-Za-z]{1,6}\d{0,3}[A-Za-z]{0,3}|TCRgd|TCRb|FoxP3|HLADR|SIRPa|CXCR3|CXCR5)(?:$|[_\-\s])")

def normalize_marker(m: str) -> str:
    m = m.strip()
    m = m.replace(".", "")  # CD45.2 -> CD452 if you want; can adjust
    m = m.replace("/", "_")
    # unify case for mapping lookup
    # keep original case style for readability but use key for equivalences
    key = m.upper()
    if key in CANON_EQUIV:
        return CANON_EQUIV[key]
    return m

def extract_marker_from_pns(pns: str) -> Optional[str]:
    if pns is None:
        return None
    s = str(pns).strip()
    if s == "" or s.lower() == "nan":
        return None

    # quick drop by keywords
    for kw in DROP_PNS_KEYWORDS:
        if kw.lower() in s.lower():
            return None

    # Try pattern match
    # Common format "145Nd_CD4" -> want "CD4"
    # We'll split on "_" and examine tokens too.
    parts = re.split(r"[_\-\s]+", s)
    # First, prefer explicit CD / TCR / FoxP3 / etc. tokens
    for tok in parts:
        t = tok.strip()
        if t == "":
            continue
        # ignore isotope prefix tokens like "145Nd"
        if re.match(r"^\d{2,3}[A-Za-z]{1,3}$", t):
            continue
        if re.match(r"^[A-Za-z]{1,3}\d{2,3}[A-Za-z]{0,3}$", t):
            # might be isotope-like without leading digits; still not a marker
            # we'll not accept based on this alone
            pass
        # accept common marker-like strings
        if re.match(r"^(CD\d{1,3}[A-Za-z]{0,2}|CCR\d|CXCR\d|ICOS|CTLA4|PD1|PDL1|PDL2|HLADR|IGD|IGM|IGA|IGG|FOXP3|TCRGD|TCRB|LAG3)$", t.upper()):
            return normalize_marker(t)

    # Fallback regex scan
    m = MARKER_RE.search(" " + s + " ")
    if m:
        return normalize_marker(m.group(1))

    return None

def should_drop(pnn: str, pns: str, marker: Optional[str]) -> bool:
    # If we extracted a marker, keep it
    if marker is not None:
        return False

    # If PnS indicates tech channels
    s = str(pns) if pns is not None else ""
    for kw in DROP_PNS_KEYWORDS:
        if kw.lower() in s.lower():
            return True

    # If PnN itself is clearly a technical channel
    pnn_s = str(pnn) if pnn is not None else ""
    if pnn_s in ["Time", "Event_length", "Center", "Offset", "Width", "Residual"]:
        return True

    # If it's an isotope channel with no marker in PnS => likely drop
    for pref in PNN_TECH_PREFIXES:
        if pnn_s.startswith(pref):
            return True

    return True  # default drop if no marker inferred


# ----------------------------
# Core processing
# ----------------------------

def list_fcs_files(study_dir: str) -> List[str]:
    out = []
    for root, _, files in os.walk(study_dir):
        for f in files:
            if f.lower().endswith(".fcs"):
                out.append(os.path.join(root, f))
    return sorted(out)

def parse_channels(fcs_path: str) -> pd.DataFrame:
    meta, _ = parse(fcs_path, reformat_meta=True, channel_naming="$PnN")
    ch = meta["_channels_"].copy()
    # ch has columns like $PnS, $PnN
    # ensure consistent access
    if "$PnS" not in ch.columns or "$PnN" not in ch.columns:
        # sometimes meta might differ; still try
        raise ValueError(f"Missing $PnS/$PnN in channels for {fcs_path}")
    ch = ch.reset_index().rename(columns={"Channel Number": "channel_number"})
    return ch[["channel_number", "$PnN", "$PnS"]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies_root", required=True, help="Root dir containing SDYxxxx folders")
    ap.add_argument("--study_ids", nargs="+", required=True, help="List of study folder names, e.g. SDY1733 SDY2011")
    ap.add_argument("--out_dir", required=True, help="Output directory, e.g. runs/global")
    ap.add_argument("--max_files_per_study", type=int, default=0, help="0 = all; otherwise limit for faster scanning")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    ambiguous: List[Dict[str, Any]] = []

    total_files = 0
    for sid in args.study_ids:
        study_dir = os.path.join(args.studies_root, sid)
        if not os.path.isdir(study_dir):
            raise FileNotFoundError(f"Study dir not found: {study_dir}")

        fcs_files = list_fcs_files(study_dir)
        if args.max_files_per_study and args.max_files_per_study > 0:
            fcs_files = fcs_files[: args.max_files_per_study]

        print(f"[INFO] {sid}: found {len(fcs_files)} .fcs files")
        total_files += len(fcs_files)

        for fcs_path in fcs_files:
            try:
                ch = parse_channels(fcs_path)
            except Exception as e:
                print(f"[WARN] Failed to parse {fcs_path}: {e}")
                continue

            for _, r in ch.iterrows():
                pnn = str(r["$PnN"]) if r["$PnN"] is not None else ""
                pns = str(r["$PnS"]) if r["$PnS"] is not None else ""
                marker = extract_marker_from_pns(pns)

                drop = should_drop(pnn, pns, marker)
                # Ambiguity heuristic: PnS contains multiple plausible markers separated by '_' etc.
                # We'll just flag if >1 match by regex
                matches = MARKER_RE.findall(" " + pns + " ")
                if marker is None and len(matches) > 1:
                    ambiguous.append({
                        "study_id": sid,
                        "file_path": fcs_path,
                        "pnn": pnn,
                        "pns": pns,
                        "matches": "|".join(sorted(set(matches))),
                    })

                rows.append({
                    "study_id": sid,
                    "file_path": fcs_path,
                    "channel_number": int(r["channel_number"]) if str(r["channel_number"]).isdigit() else r["channel_number"],
                    "pnn": pnn,
                    "pns": pns,
                    "marker": marker if marker is not None else "",
                    "keep": 0 if drop else 1,
                })

    df = pd.DataFrame(rows)

    # Build global marker vocab from kept markers
    kept = df[df["keep"] == 1].copy()
    kept_markers = sorted([m for m in kept["marker"].unique().tolist() if m != ""])

    marker_vocab = {m: i for i, m in enumerate(kept_markers)}

    mapping_csv = os.path.join(args.out_dir, "global_mapping.csv")
    vocab_json = os.path.join(args.out_dir, "marker_vocab.json")
    amb_csv = os.path.join(args.out_dir, "ambiguous_markers.csv")

    df.to_csv(mapping_csv, index=False)
    with open(vocab_json, "w") as f:
        json.dump(marker_vocab, f, indent=2, sort_keys=True)

    if ambiguous:
        pd.DataFrame(ambiguous).to_csv(amb_csv, index=False)
    else:
        # still create empty file for consistency
        pd.DataFrame(columns=["study_id","file_path","pnn","pns","matches"]).to_csv(amb_csv, index=False)

    print("\n[SUMMARY]")
    print(f"  studies: {args.study_ids}")
    print(f"  files scanned: {total_files}")
    print(f"  keep channels: {int(df['keep'].sum())}")
    print(f"  unique kept markers: {len(kept_markers)}")
    print(f"  wrote: {mapping_csv}")
    print(f"  wrote: {vocab_json}")
    print(f"  wrote: {amb_csv}")


if __name__ == "__main__":
    main()
