
import pandas as pd


def aggregate_by_category(
    df, category_column, numeric_column, agg_func="mean"
):
    return (
        df.groupby(category_column)[numeric_column]
        .agg(agg_func)
        .reset_index()
    )


def sort_data(df, column, ascending=True):
    return df.sort_values(
        by=column,
        ascending=ascending,
        kind="mergesort"
    )


def filter_data(df, column, condition, value):

    if condition == "greater":
        result = df[df[column] > value]

    elif condition == "less":
        result = df[df[column] < value]

    elif condition == "equal":
        result = df[df[column] == value]

    elif condition == "greater_equal":
        result = df[df[column] >= value]

    elif condition == "less_equal":
        result = df[df[column] <= value]

    elif condition == "not_equal":
        result = df[df[column] != value]

    else:
        raise ValueError("Unsupported filter condition")

    return result


def calculate_category_percentage(df, column):

    result = (
        df[column]
        .value_counts(normalize=True, sort=True)
        .sort_values(ascending=False, kind="mergesort") * 100
    )

    result = result.reset_index()
    result.columns = [column, "Percentage"]

    return result


def count_by_category(df, column):

    result = (
        df[column]
        .value_counts()
        .sort_values(ascending=False, kind="mergesort")
        .reset_index()
    )

    result.columns = [column, "Count"]

    return result


def get_top_n(df, column, n=5, ascending=False):

    return df.sort_values(
        by=column,
        ascending=ascending,
        kind="mergesort"
    ).head(n)


def calculate_cumulative_sum(df, column):

    result = df.copy()
    result["Cumulative_Sum"] = result[column].cumsum()

    return result


def calculate_percentage_of_total(df, column):

    result = df.copy()
    total = result[column].sum()

    if total == 0:
        result["Percentage"] = 0
    else:
        result["Percentage"] = (
            result[column] / total
        ) * 100

    return result


def calculate_correlation(df, column1=None, column2=None):
    """
    Calculate all unique pairwise Pearson correlations
    among eligible numerical columns.

    column1 and column2 remain optional for compatibility
    with existing analysis rules.
    """

    numeric_df = df.select_dtypes(include="number").copy()

    # Exclude common identifier columns
    id_columns = [
        column for column in numeric_df.columns
        if (
            column.lower().endswith("_id")
            or column.lower() in {
                "id",
                "employee_id",
                "customer_id",
                "order_id",
                "ticket_id"
            }
        )
    ]

    numeric_df = numeric_df.drop(
        columns=id_columns,
        errors="ignore"
    )

    if numeric_df.shape[1] < 2:
        return pd.DataFrame(columns=[
            "Rank",
            "Column 1",
            "Column 2",
            "Correlation",
            "Strength",
            "Direction"
        ])

    correlation_matrix = numeric_df.corr(method="pearson")

    results = []
    columns = correlation_matrix.columns.tolist()

    # Extract each unique pair only once.
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            value = correlation_matrix.iloc[i, j]

            if pd.isna(value):
                continue

            absolute_value = abs(float(value))

            if absolute_value >= 0.70:
                strength = "Strong"
            elif absolute_value >= 0.40:
                strength = "Moderate"
            elif absolute_value >= 0.20:
                strength = "Weak"
            else:
                strength = "Very Weak"

            if value > 0:
                direction = "Positive"
            elif value < 0:
                direction = "Negative"
            else:
                direction = "No Linear Relationship"

            results.append({
                "Column 1": columns[i],
                "Column 2": columns[j],
                "Correlation": round(float(value), 4),
                "Strength": strength,
                "Direction": direction,
                "_absolute_correlation": absolute_value
            })

    result_df = pd.DataFrame(results)

    if result_df.empty:
        return pd.DataFrame(columns=[
            "Rank",
            "Column 1",
            "Column 2",
            "Correlation",
            "Strength",
            "Direction"
        ])

    result_df = result_df.sort_values(
        by="_absolute_correlation",
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    result_df.insert(
        0,
        "Rank",
        range(1, len(result_df) + 1)
    )

    result_df = result_df.drop(
        columns=["_absolute_correlation"]
    )

    return result_df


def employee_count_by_year(df, date_column):

    result = df.copy()

    result[date_column] = pd.to_datetime(
        result[date_column],
        errors="coerce"
    )

    result = result.dropna(subset=[date_column])
    result["Year"] = result[date_column].dt.year

    return (
        result.groupby("Year")
        .size()
        .reset_index(name="Record_Count")
    )


def cross_tabulate(df, column1, column2):
    return pd.crosstab(df[column1], df[column2])


def create_pivot_table(
    df, index, columns, values, agg_func="mean"
):
    return pd.pivot_table(
        df,
        index=index,
        columns=columns,
        values=values,
        aggfunc=agg_func
    )


def analyze_dataset(df, analysis_rules):

    analysis_results = {}

    for name, rules in analysis_rules.items():

        operation = rules["operation"]

        if operation == "aggregate":

            result = aggregate_by_category(
                df,
                rules["category_column"],
                rules["numeric_column"],
                rules.get("agg_func", "mean")
            )

        elif operation == "sort":

            result = sort_data(
                df,
                rules["column"],
                rules.get("ascending", True)
            )

        elif operation == "filter":

            result = filter_data(
                df,
                rules["column"],
                rules["condition"],
                rules["value"]
            )

        elif operation == "percentage":

            result = calculate_category_percentage(
                df,
                rules["column"]
            )

        elif operation == "count":

            result = count_by_category(
                df,
                rules["column"]
            )

        elif operation == "top_n":

            result = get_top_n(
                df,
                rules["column"],
                rules.get("n", 5),
                rules.get("ascending", False)
            )

        elif operation == "cumulative_sum":

            result = calculate_cumulative_sum(
                df,
                rules["column"]
            )

        elif operation == "percentage_of_total":

            result = calculate_percentage_of_total(
                df,
                rules["column"]
            )

        elif operation == "correlation":

            # Calculate all eligible numerical relationships.
            result = calculate_correlation(df)

        elif operation == "crosstab":

            result = cross_tabulate(
                df,
                rules["column1"],
                rules["column2"]
            )

        elif operation == "pivot":

            result = create_pivot_table(
                df,
                rules["index"],
                rules["columns"],
                rules["values"],
                rules.get("agg_func", "mean")
            )

        elif operation == "count_by_year":

            result = employee_count_by_year(
                df,
                rules["date_column"]
            )

        else:
            raise ValueError(
                f"Unsupported analysis operation: {operation}"
            )

        analysis_results[name] = result

    return analysis_results


def get_analysis_summary(analysis_results):

    summary_rows = []

    for name, result in analysis_results.items():

        if isinstance(result, pd.DataFrame):

            description = (
                f"{len(result)} records returned; "
                f"{len(result.columns)} columns"
            )

            if result.empty:
                result_value = "No records found"
            else:
                result_value = "See detailed results below"

        elif isinstance(result, pd.Series):

            description = f"{len(result)} values returned"
            result_value = "See detailed results below"

        elif isinstance(result, (int, float)):

            description = "Calculated numerical result"
            result_value = result

        else:

            description = str(result)
            result_value = str(result)

        summary_rows.append({
            "Analysis": name.replace("_", " ").title(),
            "Summary": description,
            "Result": result_value
        })

    return pd.DataFrame(summary_rows)




