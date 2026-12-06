"""CICIDS flow ingestion: metadata splitting and raw column alignment."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Metadata columns commonly present in CICIDS CSV exports that are not model inputs.
METADATA_COLUMNS: tuple[str, ...] = (
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
)


def _strip_and_deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with stripped column names, keeping the first of duplicates."""
    out = df.copy()
    stripped = [str(col).strip() for col in out.columns]
    out.columns = stripped
    if out.columns.has_duplicates:
        # Keep first occurrence so downstream column indexing stays unambiguous.
        out = out.loc[:, ~out.columns.duplicated(keep="first")]
    return out


def split_metadata(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split optional CICIDS metadata columns from feature columns.

    Strips leading/trailing whitespace from all column names first because
    CICIDS exports frequently pad headers (e.g. `' Dst Port'`).

    Returns:
        `(metadata_df, features_df)` preserving the original DataFrame index.
    """
    cleaned = _strip_and_deduplicate_columns(df)
    present_meta = [col for col in METADATA_COLUMNS if col in cleaned.columns]
    metadata_df = cleaned[present_meta].copy() if present_meta else pd.DataFrame(index=cleaned.index)
    features_df = cleaned.drop(columns=present_meta)
    return metadata_df, features_df


def align_raw(
    df: pd.DataFrame,
    raw_columns: Sequence[str],
    *,
    warn_missing_ratio: float = 0.30,
) -> tuple[pd.DataFrame, list[str]]:
    """Align an arbitrary flow DataFrame to the exact raw columns expected by preprocessing.

    Steps:
    1. Strip whitespace from column names.
    2. Track which expected `raw_columns` are absent and warn if >30% are missing.
    3. Reindex to `raw_columns` in exact training order (dropping extra columns).
    4. Coerce all values to numeric, map +/-inf to NaN, fill NaN with 0.0, return float64.
    """
    expected = list(raw_columns)
    if not expected:
        raise ValueError("raw_columns must be a non-empty sequence")

    cleaned = _strip_and_deduplicate_columns(df)
    missing_cols = [col for col in expected if col not in cleaned.columns]

    missing_ratio = len(missing_cols) / len(expected)
    if missing_ratio > warn_missing_ratio:
        msg = (
            f"{len(missing_cols)}/{len(expected)} ({missing_ratio:.1%}) expected raw columns "
            f"are missing; upload must be a CICIDS-style flow file. "
            f"Sample missing: {missing_cols[:5]}"
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    if len(cleaned) == 0:
        empty = pd.DataFrame(index=cleaned.index, columns=expected, dtype=np.float64)
        return empty.fillna(0.0), missing_cols

    reindexed = cleaned.reindex(columns=expected)
    # Coerce column-by-column so corrupt string cells become NaN rather than failing the batch.
    numeric_cols: dict[str, pd.Series] = {}
    for col in expected:
        series = pd.to_numeric(reindexed[col], errors="coerce")
        series = series.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        numeric_cols[col] = series.astype(np.float64)

    aligned_df = pd.DataFrame(numeric_cols, index=cleaned.index, columns=expected)
    return aligned_df, missing_cols
