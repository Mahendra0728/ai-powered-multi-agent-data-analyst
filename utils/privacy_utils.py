"""Privacy boundary for every outbound AI prompt.

Raw records and real categorical values never cross this boundary.  Column
aliases are used so a provider does not receive potentially sensitive names.
"""
import hashlib
import json
import re

import pandas as pd


def _kind(series):
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    return "text" if series.nunique(dropna=True) > max(20, len(series) // 2) else "categorical"


def build_private_metadata(df):
    """Return only aliases, types, counts and locally detected issue labels."""
    aliases, columns = {}, {}
    for index, column in enumerate(df.columns, 1):
        alias = f"C{index:03d}"
        aliases[alias] = str(column)
        series = df[column]
        issues = []
        if series.isna().any():
            issues.append("missing values")
        if pd.api.types.is_numeric_dtype(series) and (series.dropna() < 0).any():
            issues.append("negative values")
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            text = series.dropna().astype(str)
            if not text.empty and (text != text.str.strip()).any():
                issues.append("leading or trailing whitespace")
            if not text.empty and text.str.strip().str.casefold().nunique() < text.nunique():
                issues.append("case or spacing variants")
        columns[alias] = {"kind": _kind(series), "dtype": str(series.dtype),
                          "missing_count": int(series.isna().sum()),
                          "unique_count": int(series.nunique(dropna=True)), "issues": issues}
    return {"row_count": int(len(df)), "column_count": int(len(df.columns)),
            "duplicate_rows_detected": bool(df.duplicated().any()), "columns": columns}, aliases


def restore_aliases(value, aliases):
    """Translate a model response back locally; only exact aliases are changed."""
    if isinstance(value, str):
        return aliases.get(value, value)
    if isinstance(value, list):
        return [restore_aliases(item, aliases) for item in value]
    if isinstance(value, dict):
        return {restore_aliases(key, aliases): restore_aliases(item, aliases) for key, item in value.items()}
    return value


def safe_cache_key(metadata, purpose):
    """A prompt-only key: never hashes or persists raw dataset content."""
    material = json.dumps({"purpose": purpose, "metadata": metadata}, sort_keys=True)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def local_category_rules(df):
    """Normalize only case/whitespace variants locally; values never leave process memory."""
    rules = {}
    for column in df.columns:
        series = df[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        values = series.dropna()
        groups = {}
        for value in values.unique():
            normalized = " ".join(str(value).strip().casefold().split())
            groups.setdefault(normalized, []).append(value)
        mapping = {}
        counts = values.value_counts()
        for normalized, variants in groups.items():
            if len(variants) > 1:
                mapping[normalized] = str(max(variants, key=lambda item: counts.get(item, 0)))
        if mapping:
            rules[str(column)] = {"standardize_categories": mapping}
    return rules
