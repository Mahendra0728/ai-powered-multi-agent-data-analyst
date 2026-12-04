
import pandas as pd


def get_dataset_shape(df):
    return df.shape


def get_data_types(df):
    return df.dtypes


def get_missing_values(df):
    return df.isnull().sum()


def get_missing_percentage(df):
    if len(df) == 0:
        return pd.Series(0, index=df.columns, dtype=float)

    return (df.isnull().sum() / len(df)) * 100


def get_duplicate_count(df):
    return df.duplicated().sum()


def get_unique_values(df):
    return df.nunique()


def get_numeric_summary(df):
    return df.describe()


def get_categorical_summary(df):
    categorical_df = df.select_dtypes(
        include=["object", "category", "string"]
    )

    if categorical_df.empty:
        return pd.DataFrame()

    return categorical_df.describe()


def detect_outliers_iqr(df):

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    outlier_results = {}

    for column in numerical_columns:

        series = df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - (1.5 * iqr)
        upper_limit = q3 + (1.5 * iqr)

        outliers = df[
            (df[column] < lower_limit) |
            (df[column] > upper_limit)
        ]

        outlier_results[column] = {
            "lower_limit": lower_limit,
            "upper_limit": upper_limit,
            "outlier_count": len(outliers),
            "outlier_records": outliers
        }

    return outlier_results


def get_column_profile(df):

    profile = pd.DataFrame({
        "Data_Type": df.dtypes.astype(str),
        "Non_Null_Count": df.count(),
        "Missing_Count": df.isnull().sum(),
        "Missing_Percentage": get_missing_percentage(df),
        "Unique_Count": df.nunique()
    })

    return profile


def profile_dataset(df):

    rows, columns = get_dataset_shape(df)

    profile = {
        "total_rows": rows,
        "total_columns": columns,
        "data_types": get_data_types(df),
        "missing_values": get_missing_values(df),
        "missing_percentage": get_missing_percentage(df),
        "duplicate_rows": get_duplicate_count(df),
        "unique_counts": get_unique_values(df),
        "numeric_summary": get_numeric_summary(df),
        "categorical_summary": get_categorical_summary(df),
        "column_profile": get_column_profile(df),
        "outlier_analysis": detect_outliers_iqr(df)
    }

    return profile



