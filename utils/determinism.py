"""Stable fingerprints for datasets and rule-generation inputs."""
import hashlib
import json

import pandas as pd


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Return a content-and-schema fingerprint for a DataFrame.

    Includes column names, dtypes, index and row values. Identical frames in
    the same row order receive the same fingerprint.
    """
    if df is None:
        raise ValueError("Cannot fingerprint a missing DataFrame.")

    metadata = {
        "columns": [str(column) for column in df.columns],
        "dtypes": [str(dtype) for dtype in df.dtypes],
        "shape": list(df.shape),
        "index_names": [str(name) for name in df.index.names],
    }
    digest = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, default=str).encode("utf-8")
    )

    try:
        row_hashes = pd.util.hash_pandas_object(df, index=True, categorize=True)
        digest.update(row_hashes.values.tobytes())
    except (TypeError, ValueError):
        # Fallback for columns containing unhashable Python objects.
        digest.update(df.to_json(orient="split", date_format="iso", default_handler=str).encode("utf-8"))

    return digest.hexdigest()
