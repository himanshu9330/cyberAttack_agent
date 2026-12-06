"""Unit tests for CICIDS flow metadata splitting and raw column alignment."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from sentinelai.ingest.aligner import align_raw, split_metadata


def test_split_metadata_strips_headers_and_extracts_meta() -> None:
    df = pd.DataFrame(
        {
            " Flow ID ": ["f1", "f2"],
            " Source IP": ["1.1.1.1", "2.2.2.2"],
            "Destination IP ": ["3.3.3.3", "4.4.4.4"],
            "Timestamp": ["2026-01-01", "2026-01-02"],
            " Dst Port ": [80, 443],
            "Flow Duration": [100, 200],
        }
    )
    meta, feats = split_metadata(df)
    assert list(meta.columns) == ["Flow ID", "Source IP", "Destination IP", "Timestamp"]
    assert list(feats.columns) == ["Dst Port", "Flow Duration"]
    assert len(meta) == 2


def test_align_raw_handles_reordered_extra_missing_and_non_numeric() -> None:
    expected = ["Dst Port", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts"]
    df = pd.DataFrame(
        {
            "Extra Col": [999, 888],
            " Tot Fwd Pkts ": ["5", "bad"],
            " Dst Port": [443, np.inf],
            "Flow Duration": [np.nan, -np.inf],
            # Tot Bwd Pkts is missing (1/4 = 25% <= 30%, so no warning)
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aligned, missing = align_raw(df, expected)

    assert not caught
    assert missing == ["Tot Bwd Pkts"]
    assert list(aligned.columns) == expected
    assert all(dtype == np.float64 for dtype in aligned.dtypes)
    assert aligned.loc[0, "Dst Port"] == 443.0
    assert aligned.loc[0, "Tot Fwd Pkts"] == 5.0
    assert aligned.loc[1, "Dst Port"] == 0.0
    assert aligned.loc[1, "Flow Duration"] == 0.0
    assert aligned.loc[1, "Tot Fwd Pkts"] == 0.0
    assert aligned["Tot Bwd Pkts"].tolist() == [0.0, 0.0]


def test_align_raw_warns_above_30_percent_missing() -> None:
    expected = [f"col_{i}" for i in range(10)]
    df = pd.DataFrame({"col_0": [1.0], "col_1": [2.0]})  # 80% missing

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aligned, missing = align_raw(df, expected)

    assert len(missing) == 8
    assert len(aligned.columns) == 10
    assert any("CICIDS-style" in str(w.message) for w in caught)


def test_align_raw_empty_dataframe() -> None:
    expected = ["Dst Port", "Protocol"]
    df = pd.DataFrame(columns=["Dst Port"])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        aligned, missing = align_raw(df, expected)
    assert len(aligned) == 0
    assert list(aligned.columns) == expected
    assert missing == ["Protocol"]
