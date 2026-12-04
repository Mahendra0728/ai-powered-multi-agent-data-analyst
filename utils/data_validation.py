
import pandas as pd


def validate_numeric_range(df, column, min_value=None, max_value=None):

    valid_condition = pd.Series(True, index=df.index)

    if min_value is not None:
        valid_condition &= df[column] >= min_value

    if max_value is not None:
        valid_condition &= df[column] <= max_value

    valid_rows = df[valid_condition & df[column].notna()]
    invalid_rows = df[~valid_condition & df[column].notna()]
    missing_rows = df[df[column].isna()]

    return {
        "valid_records": valid_rows,
        "invalid_records": invalid_rows,
        "missing_records": missing_rows,
        "valid_count": len(valid_rows),
        "invalid_count": len(invalid_rows),
        "missing_count": len(missing_rows)
    }


def validate_categories(df, column, allowed_values):

    valid_condition = df[column].isin(allowed_values)

    valid_rows = df[valid_condition]
    invalid_rows = df[~valid_condition & df[column].notna()]
    missing_rows = df[df[column].isna()]

    return {
        "valid_records": valid_rows,
        "invalid_records": invalid_rows,
        "missing_records": missing_rows,
        "valid_count": len(valid_rows),
        "invalid_count": len(invalid_rows),
        "missing_count": len(missing_rows)
    }


def validate_date_order(df, start_column, end_column):

    start_dates = pd.to_datetime(
        df[start_column], errors="coerce"
    )

    end_dates = pd.to_datetime(
        df[end_column], errors="coerce"
    )

    missing_condition = start_dates.isna() | end_dates.isna()

    valid_condition = (
        start_dates.notna() &
        end_dates.notna() &
        (end_dates >= start_dates)
    )

    invalid_condition = (
        start_dates.notna() &
        end_dates.notna() &
        (end_dates < start_dates)
    )

    return {
        "valid_records": df[valid_condition],
        "invalid_records": df[invalid_condition],
        "missing_records": df[missing_condition],
        "valid_count": int(valid_condition.sum()),
        "invalid_count": int(invalid_condition.sum()),
        "missing_count": int(missing_condition.sum())
    }


def validate_unique_column(df, column):

    duplicate_condition = df[column].duplicated(keep=False)

    duplicate_rows = df[duplicate_condition]
    valid_rows = df[~duplicate_condition]

    return {
        "valid_records": valid_rows,
        "duplicate_records": duplicate_rows,
        "valid_count": len(valid_rows),
        "duplicate_count": len(duplicate_rows)
    }


def validate_data_type(df, column, expected_type):

    if expected_type == "numeric":

        valid_condition = pd.to_numeric(
            df[column], errors="coerce"
        ).notna()

    elif expected_type == "date":

        valid_condition = pd.to_datetime(
            df[column], errors="coerce"
        ).notna()

    elif expected_type == "text":

        valid_condition = df[column].apply(
            lambda value: isinstance(value, str)
        )

    else:
        raise ValueError("Unsupported expected type")

    valid_rows = df[valid_condition & df[column].notna()]
    invalid_rows = df[~valid_condition & df[column].notna()]
    missing_rows = df[df[column].isna()]

    return {
        "valid_records": valid_rows,
        "invalid_records": invalid_rows,
        "missing_records": missing_rows,
        "valid_count": len(valid_rows),
        "invalid_count": len(invalid_rows),
        "missing_count": len(missing_rows)
    }


def validate_dataset(df, validation_rules):

    validation_results = {}

    for name, rules in validation_rules.items():

        validation_type = rules["type"]

        if validation_type == "numeric":

            validation_results[name] = validate_numeric_range(
                df,
                rules["column"],
                rules.get("min"),
                rules.get("max")
            )

        elif validation_type == "categorical":

            validation_results[name] = validate_categories(
                df,
                rules["column"],
                rules["allowed_values"]
            )

        elif validation_type == "data_type":

            validation_results[name] = validate_data_type(
                df,
                rules["column"],
                rules["expected_type"]
            )

        elif validation_type == "unique":

            validation_results[name] = validate_unique_column(
                df,
                rules["column"]
            )

        elif validation_type == "date_order":

            validation_results[name] = validate_date_order(
                df,
                rules["start_column"],
                rules["end_column"]
            )

        else:
            raise ValueError(
                f"Unsupported validation type: {validation_type}"
            )

    return validation_results


def get_validation_summary(validation_results):

    summary = []

    for validation_name, result in validation_results.items():

        summary.append({
            "Validation": validation_name,
            "Valid_Count": result.get("valid_count", 0),
            "Invalid_Count": result.get("invalid_count", 0),
            "Missing_Count": result.get("missing_count", 0),
            "Duplicate_Count": result.get("duplicate_count", 0)
        })

    return pd.DataFrame(summary)
