import copy
import re
from pathlib import Path
from typing import Union

import anndata as ad
import flowio
import numpy as np
import pandas as pd


def _channels_df(text: dict) -> pd.DataFrame:
    """Format channels into a DataFrame.

    Args:
        text: original metadata

    Returns:
        a DataFrame of channels with columns PnN, PnS, etc.
    """
    channel_groups: dict = {}

    # channel groups are $PnB, $PnS, $PnN...
    for k, v in text.items():
        # Get all fields with $PnX pattern
        if re.match(r"^p\d+[a-z]$", k):
            group_key = f"Pn{k[-1].upper()}"
            if group_key not in channel_groups:
                channel_groups[group_key] = []
            # The numeric index n
            idx = int(k.lstrip("p")[:-1])
            channel_groups[group_key].append((idx, v))

    # format channels into a dataframe
    k = "PnN"
    df_groups = pd.DataFrame(channel_groups.get(k), columns=["n", k]).set_index("n")

    for k, group in channel_groups.items():
        if k == "PnN":
            continue
        df_group = pd.DataFrame(group, columns=["n", k]).set_index("n")
        df_groups = df_groups.join(df_group)

    # reorder df_groups columns
    df_groups.insert(0, "PnN", df_groups.pop("PnN"))
    if "PnS" in df_groups.columns:
        df_groups.insert(1, "PnS", df_groups.pop("PnS"))
    # convert nan to '' otherwise saving to anndata will error
    df_groups.fillna("", inplace=True)

    # make sure channels are sorted by n
    return df_groups.sort_index()


def _get_spill_matrix(matrix_string: str) -> pd.DataFrame:
    """Generate a spill matrix for string.

    Code is modified from: https://github.com/whitews/FlowUtils
    Pedersen NW, Chandran PA, Qian Y, et al. Automated Analysis of Flow Cytometry
    Data to Reduce Inter-Lab Variation in the Detection of Major Histocompatibility
    Complex Multimer-Binding T Cells. Front Immunol. 2017;8:858.
    Published 2017 Jul 26. doi:10.3389/fimmu.2017.00858

    Args:
        matrix_string: string value extracted from the 'spill' parameter of the FCS file
    """
    matrix_list = matrix_string.split(",")
    n = int(matrix_list[0])
    header = matrix_list[1 : (n + 1)]
    header = [i.strip().replace("\n", "") for i in header]
    values = [i.strip().replace("\n", "") for i in matrix_list[n + 1 :]]
    matrix = np.reshape(list(map(float, values)), (n, n))
    matrix_df = pd.DataFrame(matrix)
    matrix_df = matrix_df.rename(
        index=dict(zip(matrix_df.columns.to_list(), header)),
        columns=dict(zip(matrix_df.columns.to_list(), header)),
    )
    return matrix_df


class ReadFCS:
    """Read in fcs file using flowio.FlowData and preprocess the metadata.

    Args:
        filepath: str or Path
            location of fcs file to parse
        data_set: int. Default is 0.
            Index of retrieved data set in the fcs file.
        ignore_offset_error: Ignore data offset error.
            Default is False
        ignore_offset_discrepancy: Ignore discrepancy between the HEADER and TEXT values for the DATA byte offset location.
            Default is False
        use_header_offsets: Use the HEADER section for the data offset locations.
            Default is False. Setting this option to True also suppresses an error in cases of an offset discrepancy.
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        data_set: int = 0,
        ignore_offset_error: bool = False,
        ignore_offset_discrepancy: bool = False,
        use_header_offsets: bool = False,
    ) -> None:
        # FlowIO makes all keys lowercase in .text
        if isinstance(
            filepath, Path
        ):  # Fix for https://laminlabs.slack.com/archives/C07DB677JF6/p1737542733821819?thread_ts=1729512530.482559&cid=C07DB677JF6
            filepath = str(filepath)
        self._flow_data = flowio.read_multiple_data_sets(
            filepath,
            ignore_offset_error=ignore_offset_error,
            ignore_offset_discrepancy=ignore_offset_discrepancy,
            use_header_offsets=use_header_offsets,
        )[data_set]

        # data
        self._data = pd.DataFrame(
            np.reshape(self._flow_data.events, (-1, self._flow_data.channel_count))
        )

        # meta
        self._meta = self._flow_data.text
        self._channels = _channels_df(self._flow_data.text)

        # header
        self._header = self._flow_data.header

        # compensation matrix
        self.spill_txt = None
        self.spill = None
        spill_list = [
            self.meta.get(key)
            for key in ["spill", "spillover"]
            if self.meta.get(key) is not None
        ]
        if len(spill_list) > 0:
            self.spill_txt = spill_list[0]
            if len(self.spill_txt) > 0:  # type:ignore
                self._meta["spill"] = _get_spill_matrix(self.spill_txt)  # type:ignore

    @property
    def header(self) -> dict:
        """Header."""
        return self._header

    @property
    def channels(self) -> pd.DataFrame:
        """Channels."""
        return self._channels

    @property
    def meta(self) -> dict:
        """Metadata."""
        return self._meta

    @property
    def data(self) -> pd.DataFrame:
        """Data matrix."""
        return self._data

    def compensate(self) -> None:
        """Apply compensation to event data."""
        if self.meta["spill"] is None:
            raise AssertionError(
                "Unable to locate spillover matrix, please provide a compensation matrix"
            )
        channel_idx = [
            i
            for i, (_, row) in enumerate(self.channels.iterrows())
            if row["PnS"] not in ["", " "]
        ]

        channel_idx = [
            i
            for i, (_, row) in enumerate(self.channels.iterrows())
            if all(z not in row["PnN"].lower() for z in ["fsc", "ssc", "time"])
            and row["PnN"] in self.meta["spill"].columns
        ]

        comp_data = self.data.iloc[:, channel_idx]
        comp_data = np.linalg.solve(self.meta["spill"].values.T, comp_data.T).T
        self._data[self._data.columns[channel_idx]] = comp_data

    #     return adata
    def to_anndata(self, reindex=True) -> ad.AnnData:
        """Convert the FCS file instance to an AnnData object.

        Args:
            reindex: If True, index variables by marker_name (fallback to feature_name)
        """
        import warnings

        if "PnN" not in self.channels.columns:
            raise AssertionError("PnN field not found in the file! Cannot proceed without it.")

        var = self.channels.copy()

        # If PnS is missing, create it from PnN
        if "PnS" not in var.columns:
            var["PnS"] = var["PnN"]

        # Normalize and clean strings
        var["PnN"] = var["PnN"].fillna("").astype(str).str.strip().str.replace(r"[<>]", "", regex=True)
        var["PnS"] = var["PnS"].fillna("").astype(str).str.strip()

        # Fill empty PnS with PnN
        empty_mask = var["PnS"] == ""
        var.loc[empty_mask, "PnS"] = var.loc[empty_mask, "PnN"]

        # Add standard columns
        var["feature_name"] = var["PnN"]
        var["marker_name"] = var["PnS"]

        # Ensure AnnData-compatible index and data matrix
        var.index = var.index.astype(str)
        var.index.name = "n"
        X = self.data.copy()
        X.columns = var.index
        X.index = X.index.astype(str)

        # Convert any list-type columns to string
        for k in var.columns:
            if isinstance(var[k].iloc[0], list):
                var[k] = var[k].map(repr)

        # Define var columns to include
        base_cols = ["feature_name", "marker_name"]
        for col in ["PnB", "PnE", "PnR"]:
            if col in var.columns:
                base_cols.append(col)

        # Create AnnData object
        adata = ad.AnnData(X, var=var[base_cols])

        # Reindexing logic
        if reindex:
            adata.var = adata.var.reset_index()
            adata.var.replace({" ": ""}, inplace=True)
            adata.var.index = np.where(
                adata.var["marker_name"] == "",
                adata.var["feature_name"],
                adata.var["marker_name"],
            )

        # Handle spillover matrix
        meta = copy.deepcopy(self.meta)
        if self.meta.get("spill") is not None:
            spill_df = self.meta["spill"].copy()

            # Normalize spillover index/columns (strip and remove angle brackets)
            spill_df.columns = [c.strip().replace("<", "").replace(">", "") for c in spill_df.columns]
            spill_df.index = [i.strip().replace("<", "").replace(">", "") for i in spill_df.index]

            # Create mapping from feature_name to AnnData var index
            mapper = pd.Series(adata.var.index, index=adata.var["feature_name"])

            n_mismatch = sum(idx not in mapper for idx in spill_df.index)
            if n_mismatch > 0:
                raise AssertionError(
                    f"Spillover matrix contains {n_mismatch} channel(s) not found in data. "
                    f"Ensure spillover channel names match PnN values (feature_name)."
                )

            # Reindex spillover matrix
            spill_df = spill_df.rename(index=mapper).rename(columns=mapper)
            meta["spill"] = spill_df

        adata.uns["meta"] = meta

        # Optimize column dtypes
        for col, dtype in adata.var.dtypes.items():
            if dtype == "object":
                adata.var[col] = adata.var[col].astype("category")

        return adata



def read(
    filepath: Union[str, Path],
    reindex: bool = True,
    ignore_offset_error: bool = False,
    ignore_offset_discrepancy: bool = False,
    use_header_offsets: bool = False,
) -> ad.AnnData:
    """Read in fcs file as AnnData.

    Args:
        filepath: Location of fcs file to parse
        reindex: Whether variables will be reindexed with marker names if possible otherwise channels
        ignore_offset_error: Ignore data offset error.
        ignore_offset_discrepancy: Ignore discrepancy between the HEADER and TEXT values for the DATA byte offset location.
        use_header_offsets: Use the HEADER section for the data offset locations.
            Setting this option to True also suppresses an error in cases of an offset discrepancy.

    Returns:
        An AnnData object
    """
    fcsfile = ReadFCS(
        filepath,
        ignore_offset_error=ignore_offset_error,
        ignore_offset_discrepancy=ignore_offset_discrepancy,
        use_header_offsets=use_header_offsets,
    )
    return fcsfile.to_anndata(reindex=reindex)


def view(
    filepath: Union[str, Path],
    data_set: int = 0,
    ignore_offset_error: bool = False,
    ignore_offset_discrepancy: bool = False,
    use_header_offsets: bool = False,
    only_text: bool = False,
) -> tuple:
    """Read in file content without preprocessing for debugging.

    Args:
        filepath: Location of fcs file to parse
        data_set: Index of retrieved data set in the fcs file.
        ignore_offset_error: Ignore data offset error.
        ignore_offset_discrepancy: Ignore discrepancy between the HEADER and TEXT values for the DATA byte offset location.
        use_header_offsets: Use the HEADER section for the data offset locations.
            Setting this option to True also suppresses an error in cases of an offset discrepancy.
        only_text: Only read the “text” segment of the FCS file without loading event data.

    Returns:
        a tuple of (data, metadata)
        - data is a DataFrame
        - metadata is a dictionary

    See `flowio.FlowData`:
        https://flowio.readthedocs.io/en/latest/api.html#flowio.FlowData
    """
    flow_data = flowio.read_multiple_data_sets(
        filepath,
        ignore_offset_error=ignore_offset_error,
        ignore_offset_discrepancy=ignore_offset_discrepancy,
        use_header_offsets=use_header_offsets,
    )[data_set]

    # data
    if only_text:
        data = None
    else:
        data = np.reshape(flow_data.events, (-1, flow_data.channel_count))

    # meta
    meta = flow_data.text

    return meta, data
