
import numpy as np
import pandas as pd


# Normalize text for reliable category matching
def normalize_category_value(value):

    if pd.isna(value):
        return value

    return " ".join(
        str(value).strip().lower().split()
    )


# 1. Convert numeric-looking strings into numeric values
def convert_to_numeric(df, column):

    cleaned_df = df.copy()

    if not pd.api.types.is_numeric_dtype(cleaned_df[column]):

        numeric_values = (
            cleaned_df[column]
            .astype("string")
            .str.strip()
            .str.replace(",", "", regex=False)
        )

        cleaned_df[column] = pd.to_numeric(
            numeric_values,
            errors="coerce"
        )

    return cleaned_df


# 2. Remove duplicate rows
def remove_duplicate_rows(df):

    return df.drop_duplicates().copy()


# 3. Replace negative values with NaN
def clean_negative_values(df, column):

    cleaned_df = convert_to_numeric(df, column)

    cleaned_df.loc[
        cleaned_df[column] < 0, column
    ] = np.nan

    return cleaned_df


# 4. Clean values outside a specified numeric range
def clean_invalid_numeric_range(
    df, column, min_value=None, max_value=None
):

    cleaned_df = convert_to_numeric(df, column)

    invalid_condition = pd.Series(
        False,
        index=cleaned_df.index
    )

    if min_value is not None:

        invalid_condition |= cleaned_df[column] < min_value

    if max_value is not None:

        invalid_condition |= cleaned_df[column] > max_value

    cleaned_df.loc[
        invalid_condition, column
    ] = np.nan

    return cleaned_df


# 5. Fill missing numeric values with median
def fill_missing_numeric(df, column):

    cleaned_df = convert_to_numeric(df, column)

    median_value = cleaned_df[column].median()

    if pd.notna(median_value):

        cleaned_df[column] = cleaned_df[column].fillna(
            median_value
        )

    return cleaned_df


# 6. Fill missing categorical values with mode
def fill_missing_categorical(df, column):

    cleaned_df = df.copy()

    mode_values = cleaned_df[column].mode(dropna=True)

    if not mode_values.empty:

        cleaned_df[column] = cleaned_df[column].fillna(
            mode_values.iloc[0]
        )

    return cleaned_df


# 7. Convert column into datetime
def convert_to_datetime(df, column):

    cleaned_df = df.copy()

    cleaned_df[column] = pd.to_datetime(
        cleaned_df[column],
        format="mixed",
        errors="coerce"
    )

    return cleaned_df


# 8. Standardize text values
def standardize_text(df, column, case="title"):

    cleaned_df = df.copy()

    text = (
        cleaned_df[column]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    if case == "title":

        text = text.str.title()

    elif case == "lower":

        text = text.str.lower()

    elif case == "upper":

        text = text.str.upper()

    elif case == "preserve":

        pass

    else:

        raise ValueError(
            "Unsupported text case"
        )

    cleaned_df[column] = text

    return cleaned_df


# 9. Standardize categorical values
def standardize_categories(df, column, mapping):

    cleaned_df = df.copy()

    if not isinstance(mapping, dict):

        raise ValueError(
            f"Category mapping for '{column}' must be a dictionary."
        )

    # Normalize mapping keys
    normalized_mapping = {}

    for key, value in mapping.items():

        normalized_key = normalize_category_value(key)

        if pd.notna(normalized_key):

            normalized_mapping[normalized_key] = value

    # Normalize original values for matching
    original = cleaned_df[column]

    normalized_values = original.map(
        normalize_category_value
    )

    # Match normalized values against mapping
    mapped_values = normalized_values.map(
        normalized_mapping
    )

    # Replace only matching values
    cleaned_df[column] = mapped_values.where(
        mapped_values.notna(),
        original
    )

    return cleaned_df


# 10. Map categorical values
def map_categories(df, column, mapping):

    return standardize_categories(
        df,
        column,
        mapping
    )


# 11. Apply cleaning rules
def clean_dataset(df, cleaning_rules):

    cleaned_df = df.copy()

    # Remove duplicate rows
    if cleaning_rules.get("remove_duplicates"):

        cleaned_df = remove_duplicate_rows(
            cleaned_df
        )

    for column, rules in cleaning_rules.items():

        if column == "remove_duplicates":
            continue

        # Check whether column exists
        if column not in cleaned_df.columns:

            raise ValueError(
                f"Column '{column}' does not exist in dataset"
            )

        if not isinstance(rules, dict):

            raise ValueError(
                f"Cleaning rules for '{column}' must be a dictionary."
            )

        # Remove negative values
        if rules.get("remove_negative"):

            cleaned_df = clean_negative_values(
                cleaned_df,
                column
            )

        # Clean numeric range
        if "numeric_range" in rules:

            numeric_range = rules["numeric_range"]

            if (
                not isinstance(numeric_range, (list, tuple))
                or len(numeric_range) != 2
            ):

                raise ValueError(
                    f"Invalid numeric range for '{column}'."
                )

            min_value, max_value = numeric_range

            cleaned_df = clean_invalid_numeric_range(
                cleaned_df,
                column,
                min_value,
                max_value
            )

        # Fill missing numeric values
        if rules.get("fill_numeric"):

            cleaned_df = fill_missing_numeric(
                cleaned_df,
                column
            )

        # Fill missing categorical values
        if rules.get("fill_categorical"):

            cleaned_df = fill_missing_categorical(
                cleaned_df,
                column
            )

        # Convert to datetime
        if rules.get("datetime"):

            cleaned_df = convert_to_datetime(
                cleaned_df,
                column
            )

        # Standardize text
        if rules.get("standardize_text"):

            cleaned_df = standardize_text(
                cleaned_df,
                column,
                rules.get("case", "title")
            )

        # Standardize categorical values using mapping
        if "standardize_categories" in rules:

            cleaned_df = standardize_categories(
                cleaned_df,
                column,
                rules["standardize_categories"]
            )

        # Map categories
        if "mapping" in rules:

            cleaned_df = map_categories(
                cleaned_df,
                column,
                rules["mapping"]
            )

    return cleaned_df


# 12. Generate cleaning summary
def get_cleaning_summary(original_df, cleaned_df):

    summary = {
        "Original_Rows": len(original_df),
        "Cleaned_Rows": len(cleaned_df),
        "Rows_Removed": len(original_df) - len(cleaned_df),
        "Original_Missing_Values": original_df.isnull().sum().sum(),
        "Cleaned_Missing_Values": cleaned_df.isnull().sum().sum(),
        "Original_Duplicate_Rows": original_df.duplicated().sum(),
        "Cleaned_Duplicate_Rows": cleaned_df.duplicated().sum()
    }

    return pd.DataFrame([summary])
