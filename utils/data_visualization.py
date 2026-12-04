
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Common colour palette
CHART_COLORS = px.colors.qualitative.Set2


# Apply consistent theme to all charts
def apply_chart_theme(fig):

    fig.update_layout(
        template="plotly_white",
        colorway=CHART_COLORS,
        paper_bgcolor="white",
        plot_bgcolor="white",

        font=dict(
            family="Arial",
            size=13,
            color="#263445"
        ),

        title_font=dict(
            family="Arial",
            size=19,
            color="#17365d"
        ),

        legend=dict(
            font=dict(
                family="Arial",
                size=13,
                color="#263445"
            ),
            title_font=dict(
                size=14,
                color="#17365d"
            ),
            bgcolor="rgba(255,255,255,0.8)"
        ),

        margin=dict(
            l=70,
            r=50,
            t=80,
            b=70
        )
    )

    # X-axis formatting
    fig.update_xaxes(
        title_font=dict(
            size=15,
            color="#17365d"
        ),
        tickfont=dict(
            size=12,
            color="#263445"
        ),
        showgrid=True,
        gridcolor="#e5eaf0",
        zerolinecolor="#aab4c0"
    )

    # Y-axis formatting
    fig.update_yaxes(
        title_font=dict(
            size=15,
            color="#17365d"
        ),
        tickfont=dict(
            size=12,
            color="#263445"
        ),
        showgrid=True,
        gridcolor="#e5eaf0",
        zerolinecolor="#aab4c0"
    )

    # Preserve individually selected annotation colours.
    fig.update_annotations(
        font=dict(size=13)
    )

    # Trace colours
    for index, trace in enumerate(fig.data):

        chart_color = CHART_COLORS[
            index % len(CHART_COLORS)
        ]

        if trace.type == "pie":

            trace.marker.colors = CHART_COLORS

        elif trace.type == "heatmap":

            # Do not override the custom heatmap colour scale.
            pass

        elif trace.type in [
            "bar",
            "histogram",
            "box",
            "violin",
            "scatter"
        ]:

            trace.marker.color = chart_color

            if trace.type == "scatter":
                trace.line.color = chart_color

        else:

            if hasattr(trace, "line"):
                trace.line.color = chart_color

            if hasattr(trace, "marker"):
                trace.marker.color = chart_color

        if hasattr(trace, "textfont"):
            trace.textfont.color = "#263445"

    return fig


# 1. HISTOGRAM
def create_histogram(df, column):

    return px.histogram(
        df,
        x=column,
        title=f"Distribution of {column}",
        color_discrete_sequence=CHART_COLORS
    )


# 2. BAR CHART
def create_bar_chart(df, x_column, y_column, agg_func="mean"):

    result = (
        df.groupby(x_column)[y_column]
        .agg(agg_func)
        .reset_index()
    )

    agg_names = {
        "mean": "Average",
        "sum": "Total",
        "count": "Count",
        "max": "Maximum",
        "min": "Minimum"
    }

    title_name = agg_names.get(
        agg_func,
        agg_func.title()
    )

    return px.bar(
        result,
        x=x_column,
        y=y_column,
        title=f"{title_name} {y_column} by {x_column}",
        color=x_column,
        color_discrete_sequence=CHART_COLORS
    )


# 3. CHART DATA AGGREGATION
def aggregate_chart_data(
    df,
    x_column,
    y_column,
    agg_func="mean"
):

    chart_data = df[
        [x_column, y_column]
    ].copy()

    is_date_axis = (
        pd.api.types.is_datetime64_any_dtype(
            chart_data[x_column]
        )
        or "date" in str(x_column).lower()
        or "time" in str(x_column).lower()
    )

    if is_date_axis:

        chart_data[x_column] = pd.to_datetime(
            chart_data[x_column],
            errors="coerce"
        )

        chart_data = chart_data.dropna(
            subset=[x_column, y_column]
        )

        if chart_data.empty:
            raise ValueError(
                f"No valid date and numeric values available for {x_column}."
            )

        chart_data[x_column] = (
            chart_data[x_column]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

    result = (
        chart_data.groupby(
            x_column,
            dropna=True
        )[y_column]
        .agg(agg_func)
        .reset_index()
        .sort_values(x_column, kind="mergesort")
    )

    return result


# 4. COMMON Y-AXIS RANGE
def set_y_axis_range(fig, chart_df, y_column):

    y_min = chart_df[y_column].min()
    y_max = chart_df[y_column].max()

    padding = (y_max - y_min) * 0.05

    if padding == 0:
        padding = abs(y_max) * 0.05

    if padding == 0:
        padding = 1

    fig.update_yaxes(
        range=[
            y_min - padding,
            y_max + padding
        ]
    )

    return fig


# 5. LINE CHART
def create_line_chart(
    df,
    x_column,
    y_column,
    agg_func="mean"
):

    chart_df = aggregate_chart_data(
        df,
        x_column,
        y_column,
        agg_func
    )

    is_date_axis = (
        pd.api.types.is_datetime64_any_dtype(
            df[x_column]
        )
        or "date" in str(x_column).lower()
        or "time" in str(x_column).lower()
    )

    title = (
        f"Monthly {agg_func.title()} {y_column} by {x_column}"
        if is_date_axis
        else f"{y_column} by {x_column}"
    )

    fig = px.line(
        chart_df,
        x=x_column,
        y=y_column,
        title=title,
        markers=True,
        color_discrete_sequence=CHART_COLORS
    )

    return set_y_axis_range(
        fig,
        chart_df,
        y_column
    )


# 6. PIE CHART
def create_pie_chart(
    df,
    names_column,
    values_column,
    title
):

    fig = px.pie(
        df,
        names=names_column,
        values=values_column,
        title=title,
        color_discrete_sequence=CHART_COLORS
    )

    fig.update_traces(
        textposition="outside",
        textinfo="label+percent",
        marker=dict(
            colors=CHART_COLORS
        ),
        textfont=dict(
            color="#263445",
            size=12
        )
    )

    return fig


# 7. SCATTER PLOT
def create_scatter_plot(df, x_column, y_column):

    return px.scatter(
        df,
        x=x_column,
        y=y_column,
        title=f"{y_column} vs {x_column}",
        color_discrete_sequence=CHART_COLORS
    )


# 8. BOXPLOT
def create_boxplot(df, x_column, y_column):

    return px.box(
        df,
        x=x_column,
        y=y_column,
        title=f"{y_column} Distribution by {x_column}",
        color_discrete_sequence=CHART_COLORS
    )


# 9. CORRELATION HEATMAP
def create_correlation_heatmap(df):

    numerical_df = df.select_dtypes(
        include="number"
    ).copy()

    # Exclude common identifier columns.
    id_columns = [
        column for column in numerical_df.columns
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

    numerical_df = numerical_df.drop(
        columns=id_columns,
        errors="ignore"
    )

    if numerical_df.shape[1] < 2:
        raise ValueError(
            "At least two numerical columns are required for a heatmap."
        )

    correlation = numerical_df.corr(method="pearson")

    fig = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=correlation.columns.tolist(),
            y=correlation.index.tolist(),

            colorscale=[
                [0.0, "#2166AC"],
                [0.25, "#67A9CF"],
                [0.5, "#F7F7F7"],
                [0.75, "#EF8A62"],
                [1.0, "#B2182B"]
            ],

            zmin=-1,
            zmax=1,
            zmid=0,

            colorbar=dict(
                title="Correlation",
                tickformat=".2f"
            ),

            hovertemplate=(
                "%{y} vs %{x}"
                "<br>Correlation: %{z:.4f}"
                "<extra></extra>"
            )
        )
    )

    # Add readable annotations with contrasting text colours.
    for row_index, row_name in enumerate(correlation.index):

        for col_index, col_name in enumerate(correlation.columns):

            value = correlation.iloc[row_index, col_index]

            if pd.isna(value):
                annotation_text = "N/A"
                text_color = "#17202A"
            else:
                annotation_text = f"{value:.2f}"

                if value <= -0.55 or value >= 0.55:
                    text_color = "white"
                else:
                    text_color = "#17202A"

            fig.add_annotation(
                x=col_name,
                y=row_name,
                text=annotation_text,
                showarrow=False,
                font=dict(
                    size=13,
                    color=text_color,
                    family="Arial"
                )
            )

    number_of_columns = len(correlation.columns)

    fig.update_layout(
        title="Correlation Heatmap",

        height=max(
            650,
            number_of_columns * 65
        ),

        width=max(
            850,
            number_of_columns * 85
        ),

        xaxis=dict(
            tickangle=45,
            side="bottom",
            automargin=True
        ),

        yaxis=dict(
            autorange="reversed",
            automargin=True
        ),

        margin=dict(
            l=160,
            r=100,
            t=100,
            b=160
        )
    )

    return fig


# 10. VIOLIN PLOT
def create_violin_plot(df, x_column, y_column):

    return px.violin(
        df,
        x=x_column,
        y=y_column,
        title=f"{y_column} Distribution by {x_column}",
        color_discrete_sequence=CHART_COLORS
    )


# 11. AREA CHART
def create_area_chart(
    df,
    x_column,
    y_column,
    agg_func="mean"
):

    chart_df = aggregate_chart_data(
        df,
        x_column,
        y_column,
        agg_func
    )

    is_date_axis = (
        pd.api.types.is_datetime64_any_dtype(
            df[x_column]
        )
        or "date" in str(x_column).lower()
        or "time" in str(x_column).lower()
    )

    title = (
        f"Monthly {agg_func.title()} {y_column} by {x_column}"
        if is_date_axis
        else f"{y_column} Over {x_column}"
    )

    fig = px.area(
        chart_df,
        x=x_column,
        y=y_column,
        title=title,
        color_discrete_sequence=CHART_COLORS
    )

    return set_y_axis_range(
        fig,
        chart_df,
        y_column
    )


# 12. YEARLY HIRING CHART
def create_yearly_hiring_chart(df, date_column):

    chart_df = df.copy()

    chart_df[date_column] = pd.to_datetime(
        chart_df[date_column],
        errors="coerce"
    )

    chart_df = (
        chart_df.dropna(
            subset=[date_column]
        )
        .assign(
            Hire_Year=lambda x: x[date_column].dt.year
        )
        .groupby("Hire_Year")
        .size()
        .reset_index(
            name="Employee_Count"
        )
        .sort_values("Hire_Year", kind="mergesort")
    )

    if chart_df.empty:
        raise ValueError(
            "No valid hiring dates available for the chart."
        )

    return px.line(
        chart_df,
        x="Hire_Year",
        y="Employee_Count",
        title="Yearly Employee Hiring Trend",
        markers=True,
        color_discrete_sequence=CHART_COLORS
    )


# 13. MAIN VISUALIZATION FUNCTION
def create_visualizations(df, visualization_rules):

    visualizations = {}

    for name, rules in visualization_rules.items():

        chart_type = rules["chart_type"]

        if chart_type == "histogram":

            fig = create_histogram(
                df,
                rules["column"]
            )

        elif chart_type == "bar":

            fig = create_bar_chart(
                df,
                rules["x_column"],
                rules["y_column"],
                rules.get("agg_func", "mean")
            )

        elif chart_type == "line":

            fig = create_line_chart(
                df,
                rules["x_column"],
                rules["y_column"],
                rules.get("agg_func", "mean")
            )

        elif chart_type == "pie":

            counts = (
                df[rules["names_column"]]
                .value_counts()
                .reset_index()
            )

            counts.columns = [
                rules["names_column"],
                "Count"
            ]

            fig = create_pie_chart(
                counts,
                rules["names_column"],
                "Count",
                name.replace("_", " ").title()
            )

        elif chart_type == "scatter":

            fig = create_scatter_plot(
                df,
                rules["x_column"],
                rules["y_column"]
            )

        elif chart_type == "box":

            fig = create_boxplot(
                df,
                rules["x_column"],
                rules["y_column"]
            )

        elif chart_type == "heatmap":

            fig = create_correlation_heatmap(df)

        elif chart_type == "violin":

            fig = create_violin_plot(
                df,
                rules["x_column"],
                rules["y_column"]
            )

        elif chart_type == "area":

            fig = create_area_chart(
                df,
                rules["x_column"],
                rules["y_column"],
                rules.get("agg_func", "mean")
            )

        elif chart_type == "yearly_hiring":

            fig = create_yearly_hiring_chart(
                df,
                rules["date_column"]
            )

        else:

            raise ValueError(
                f"Unsupported chart type: {chart_type}"
            )

        # Apply styling to every chart.
        fig = apply_chart_theme(fig)

        visualizations[name] = fig

    return visualizations






