
import pandas as pd


SUPPORTED_AGGREGATIONS = [
    "sum", "mean", "count", "nunique", "min", "max"
]

SUPPORTED_CHART_TYPES = [
    "bar", "line", "pie", "histogram", "scatter",
    "box", "area", "violin", "heatmap"
]


def is_identifier_column(column):

    name = str(column).lower().replace(" ", "_")

    identifier_terms = [
        "_id",
        "id_",
        "employeeid",
        "customerid",
        "ticketid",
        "orderid",
        "record_id"
    ]

    return (
        name == "id"
        or any(term in name for term in identifier_terms)
    )


def calculate_kpis(df, kpi_rules):

    if df is None or df.empty:
        raise ValueError("No data available for KPI calculation.")

    results = []

    for rule in kpi_rules:

        column = rule.get("column")
        aggregation = rule.get("aggregation")

        if column not in df.columns:
            raise ValueError(f"KPI column '{column}' does not exist.")

        if aggregation not in SUPPORTED_AGGREGATIONS:
            raise ValueError(f"Unsupported aggregation: {aggregation}")

        series = df[column]

        if aggregation == "sum":
            value = series.sum()
        elif aggregation == "mean":
            value = series.mean()
        elif aggregation == "count":
            value = series.count()
        elif aggregation == "nunique":
            value = series.nunique()
        elif aggregation == "min":
            value = series.min()
        else:
            value = series.max()

        if pd.isna(value):
            value = 0

        results.append({
            "title": rule.get("title", column),
            "value": value,
            "column": column,
            "aggregation": aggregation,
            "description": rule.get("description", ""),
            "color": rule.get("color", "#2563EB")
        })

    return results


def apply_dashboard_filters(df, filters=None):

    filtered = df.copy()

    if not filters:
        return filtered

    for column, selected_values in filters.items():

        if column not in filtered.columns or selected_values is None:
            continue

        if isinstance(selected_values, (list, set, tuple)):
            if len(selected_values) == 0:
                continue

        if isinstance(selected_values, dict):

            if "start" not in selected_values or "end" not in selected_values:
                continue

            dates = pd.to_datetime(
                filtered[column],
                errors="coerce"
            )

            start = pd.to_datetime(selected_values["start"])
            end = pd.to_datetime(selected_values["end"])

            filtered = filtered[dates.between(start, end)]
            continue

        if (
            isinstance(selected_values, tuple)
            and len(selected_values) == 2
            and pd.api.types.is_numeric_dtype(filtered[column])
        ):

            minimum, maximum = selected_values

            filtered = filtered[
                pd.to_numeric(
                    filtered[column],
                    errors="coerce"
                ).between(minimum, maximum)
            ]
            continue

        if isinstance(selected_values, (list, tuple, set)):

            filtered = filtered[
                filtered[column].astype(str).isin(
                    [str(value) for value in selected_values]
                )
            ]

        else:

            filtered = filtered[
                filtered[column] == selected_values
            ]

    return filtered


def aggregate_values(series, aggregation):

    if aggregation == "sum":
        return series.sum()

    if aggregation == "mean":
        return series.mean()

    if aggregation == "count":
        return series.count()

    if aggregation == "nunique":
        return series.nunique()

    if aggregation == "min":
        return series.min()

    if aggregation == "max":
        return series.max()

    raise ValueError(f"Unsupported aggregation: {aggregation}")


def merge_chart_filters(chart_filters, excluded_chart=None):

    merged = {}

    for chart_index, chart_filter in chart_filters.items():

        if chart_index == excluded_chart:
            continue

        for column, values in chart_filter.items():

            if column not in merged:
                merged[column] = set(values)
            else:
                merged[column] &= set(values)

    return {
        column: list(values)
        for column, values in merged.items()
    }


def prepare_grouped_data(
    df,
    x_column,
    y_column,
    aggregation,
    chart_type
):

    working_df = df.copy()
    group_column = x_column

    # Convert date values into year groups for trend charts.
    column_name = str(x_column).lower()

    date_like = (
        pd.api.types.is_datetime64_any_dtype(
            working_df[x_column]
        )
        or "date" in column_name
        or "time" in column_name
    )

    if chart_type in ["line", "area"] and date_like:

        parsed_dates = pd.to_datetime(
            working_df[x_column],
            errors="coerce"
        )

        valid_rows = parsed_dates.notna()

        working_df = working_df.loc[valid_rows].copy()

        working_df["_dashboard_year"] = (
            parsed_dates.loc[valid_rows].dt.year
        )

        group_column = "_dashboard_year"

    # Count records if there is no Y column.
    if y_column is None:

        grouped = (
            working_df.groupby(
                group_column,
                dropna=False
            )
            .size()
            .reset_index(name="count")
        )

        value_column = "count"

    else:

        grouped = (
            working_df.groupby(
                group_column,
                dropna=False
            )[y_column]
            .agg(aggregation)
            .reset_index()
        )

        value_column = y_column

    if group_column != x_column:
        grouped = grouped.rename(
            columns={group_column: x_column}
        )

    grouped["_filter_values"] = grouped[x_column].apply(
        lambda value: [str(value)]
    )

    # Top five + Others for bar and pie charts.
    if chart_type in ["bar", "pie"] and len(grouped) > 5:

        grouped = grouped.sort_values(
            value_column,
            ascending=False,
            kind="mergesort"
        )

        top_five = grouped.head(5).copy()

        remaining = grouped.iloc[5:][x_column].tolist()

        if remaining:

            remaining_df = working_df[
                working_df[group_column].isin(remaining)
            ]

            if y_column is None:
                others_value = len(remaining_df)
            else:
                others_value = aggregate_values(
                    remaining_df[y_column],
                    aggregation
                )

            others = pd.DataFrame([{
                x_column: "Others",
                value_column: others_value,
                "_filter_values": [
                    str(value) for value in remaining
                ]
            }])

            grouped = pd.concat(
                [top_five, others],
                ignore_index=True
            )

        else:
            grouped = top_five

    if chart_type in ["line", "area"]:

        try:
            grouped = grouped.sort_values(x_column, kind="mergesort")
        except (TypeError, ValueError):
            pass

    return grouped


def prepare_chart_data(df, chart_rule):

    if df is None or df.empty:
        return pd.DataFrame()

    chart_type = chart_rule.get("chart_type")
    x_column = chart_rule.get("x_column")
    y_column = chart_rule.get("y_column")
    aggregation = chart_rule.get("aggregation", "sum")

    if chart_type not in SUPPORTED_CHART_TYPES:
        raise ValueError(f"Unsupported chart type: {chart_type}")

    for column in [x_column, y_column]:

        if column and column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist.")

    # Do not sum or average ID columns for line/area trends.
    if (
        chart_type in ["line", "area"]
        and y_column is not None
        and is_identifier_column(y_column)
    ):
        y_column = None
        aggregation = "count"
        chart_rule["y_column"] = None
        chart_rule["aggregation"] = "count"

        if not chart_rule.get("y_axis_title"):
            chart_rule["y_axis_title"] = "Number of Records"

    if chart_type == "histogram":

        if not x_column:
            raise ValueError("Histogram requires x_column.")

        if not pd.api.types.is_numeric_dtype(df[x_column]):
            raise ValueError("Histogram requires a numeric column.")

        return df[[x_column]].dropna()

    if chart_type == "scatter":

        if not x_column or not y_column:
            raise ValueError("Scatter requires X and Y columns.")

        if not pd.api.types.is_numeric_dtype(df[x_column]):
            raise ValueError("Scatter X must be numeric.")

        if not pd.api.types.is_numeric_dtype(df[y_column]):
            raise ValueError("Scatter Y must be numeric.")

        return df[[x_column, y_column]].dropna()

    if chart_type in ["box", "violin"]:

        if not y_column:
            raise ValueError(f"{chart_type} requires y_column.")

        if not pd.api.types.is_numeric_dtype(df[y_column]):
            raise ValueError(f"{chart_type} requires numeric y_column.")

        columns = [y_column]

        if x_column:
            columns.insert(0, x_column)

        return df[columns].dropna()

    if chart_type == "heatmap":

        numeric_df = df.select_dtypes(include="number")

        if numeric_df.shape[1] < 2:
            raise ValueError(
                "Heatmap requires at least two numeric columns."
            )

        return numeric_df.corr()

    if chart_type in ["bar", "pie", "line", "area"]:

        if not x_column:
            raise ValueError(f"{chart_type} requires x_column.")

        if aggregation not in SUPPORTED_AGGREGATIONS:
            raise ValueError(f"Unsupported aggregation: {aggregation}")

        if (
            y_column
            and aggregation in ["sum", "mean"]
            and not pd.api.types.is_numeric_dtype(df[y_column])
        ):
            raise ValueError(
                f"{aggregation} requires a numeric Y column."
            )

        return prepare_grouped_data(
            df,
            x_column,
            y_column,
            aggregation,
            chart_type
        )

    raise ValueError(f"Unsupported chart type: {chart_type}")


def prepare_dashboard_data(
    df,
    dashboard_rules,
    filters=None,
    chart_filters=None
):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if not isinstance(dashboard_rules, dict):
        raise ValueError("Dashboard rules must be a dictionary.")

    chart_filters = chart_filters or {}

    slicer_df = apply_dashboard_filters(
        df,
        filters
    )

    all_chart_filters = merge_chart_filters(chart_filters)

    kpi_df = apply_dashboard_filters(
        slicer_df,
        all_chart_filters
    )

    if kpi_df.empty:
        return {
            "filtered_df": kpi_df,
            "kpis": [],
            "charts": [],
            "status": "empty"
        }

    kpis = calculate_kpis(
        kpi_df,
        dashboard_rules.get("kpis", [])
    )

    charts = []

    for index, chart_rule in enumerate(
        dashboard_rules.get("charts", [])
    ):

        other_chart_filters = merge_chart_filters(
            chart_filters,
            excluded_chart=index
        )

        chart_df = apply_dashboard_filters(
            slicer_df,
            other_chart_filters
        )

        chart_data = prepare_chart_data(
            chart_df,
            chart_rule
        )

        charts.append({
            "chart_rule": chart_rule,
            "chart_data": chart_data
        })

    return {
        "filtered_df": kpi_df,
        "kpis": kpis,
        "charts": charts,
        "status": "success"
    }
