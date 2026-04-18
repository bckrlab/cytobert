import json
import argparse
from pathlib import Path
import anndata as ad


def extract_mapping(adata, channel_key="raw_channel", marker_key="marker"):
    """
    Extract raw_channel -> marker mapping from AnnData.var
    """
    if channel_key not in adata.var.columns:
        raise KeyError(f"'{channel_key}' not found in adata.var")

    if marker_key not in adata.var.columns:
        raise KeyError(f"'{marker_key}' not found in adata.var")

    mapping = (
        adata.var[[channel_key, marker_key]]
        .dropna()
        .drop_duplicates()
        .set_index(channel_key)[marker_key]
        .to_dict()
    )

    return mapping


def main(args):
    input_path = Path(args.input)
    all_mappings = {}

    if input_path.is_file():
        adata = ad.read_h5ad(input_path)
        all_mappings = extract_mapping(
            adata,
            channel_key=args.channel_key,
            marker_key=args.marker_key,
        )

    elif input_path.is_dir():
        for h5ad_file in sorted(input_path.glob("*.h5ad")):
            adata = ad.read_h5ad(h5ad_file)
            mapping = extract_mapping(
                adata,
                channel_key=args.channel_key,
                marker_key=args.marker_key,
            )
            all_mappings.update(mapping)

    else:
        raise ValueError("Input must be a .h5ad file or a directory")

    # Save JSON
    with open(args.output, "w") as f:
        json.dump(all_mappings, f, indent=2, sort_keys=True)

    print(f"Saved mapping with {len(all_mappings)} entries → {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate raw_channel → marker mapping from AnnData (.h5ad)"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to a .h5ad file or directory containing .h5ad files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="raw_channel_to_marker.json",
        help="Output JSON file",
    )
    parser.add_argument(
        "--channel_key",
        type=str,
        default="raw_channel",
        help="Column name in adata.var for raw channel",
    )
    parser.add_argument(
        "--marker_key",
        type=str,
        default="marker",
        help="Column name in adata.var for marker name",
    )

    args = parser.parse_args()
    main(args)
