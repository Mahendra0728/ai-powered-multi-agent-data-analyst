import streamlit as st
import hashlib
import pandas as pd
import html
import textwrap
import secrets
from pathlib import Path
import plotly.express as px

from workflow.graph import workflow
from agents.dashboard_agent import DashboardAgent
from utils.reporting import generate_html_report

from utils.database_loader import (
    create_database_engine,
    get_database_tables
)


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI-Powered Multi-Agent Data Analyst",
    page_icon="📊",
    layout="wide"
)

dashboard_agent = DashboardAgent()


# ==========================================================
# 2. SESSION STATE
# ==========================================================

defaults = {
    "analysis_result": None,
    "uploaded_file_hash": None,
    "active_source": None,
    "database_config": None,
    "database_tables": [],
    "dashboard_rules": None,
    "dashboard_chart_filters": {},
    "dashboard_reset": 0,
    "report_path": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value

if "session_report_id" not in st.session_state:
    st.session_state["session_report_id"] = secrets.token_urlsafe(16)


def reset_dashboard():

    st.session_state["dashboard_rules"] = None
    st.session_state["dashboard_chart_filters"] = {}
    st.session_state["report_path"] = None
    st.session_state["dashboard_reset"] += 1


# ==========================================================
# 2A. DASHBOARD AND REPORT PREPARATION
# ==========================================================

def prepare_dashboard_and_report(result):
    """Prepare the dashboard and automatically generate the HTML report."""
    cleaned_df = result.get("cleaned_df")
    if cleaned_df is None or cleaned_df.empty:
        raise ValueError("Cleaned dataset is unavailable.")

    try:
        dashboard_rules = dashboard_agent.generate_rules(
            df=cleaned_df,
            analysis_results=result.get("analysis_results", {}),
            analysis_summary=result.get("analysis_summary")
        )
        if len(dashboard_rules.get("kpis", [])) != 3:
            raise ValueError("Exactly 3 KPIs are required.")
        if len(dashboard_rules.get("slicers", [])) != 2:
            raise ValueError("Exactly 2 slicers are required.")
        if len(dashboard_rules.get("charts", [])) != 4:
            raise ValueError("Exactly 4 charts are required.")

        dashboard_result = dashboard_agent.run(
            df=cleaned_df,
            dashboard_rules=dashboard_rules,
            filters=None,
            chart_filters=None
        )
        dashboard_data = dashboard_result["dashboard_data"]
        result["dashboard_rules"] = dashboard_rules
        result["dashboard_data"] = dashboard_data
        result["dashboard_status"] = dashboard_result["status"]
        result["dashboard_error"] = None

        # Preserve the original automatic Reporting Agent workflow:
        # create the report immediately after dashboard preparation.
        report_path = generate_html_report(
            df=result["df"],
            cleaned_df=cleaned_df,
            profile_results=result.get("profile_results"),
            analysis_summary=result.get("analysis_summary"),
            analysis_results=result.get("analysis_results", {}),
            validation_summary=result.get("validation_summary"),
            cleaning_summary=result.get("cleaning_summary"),
            preprocessing_rules=result.get("preprocessing_rules"),
            visualizations=result.get("visualizations", {}),
            dashboard_rules=dashboard_rules,
            dashboard_data=dashboard_data,
            output_path=("reports/" + st.session_state["session_report_id"] + "/data_analysis_report.html")
        )
        result["report_path"] = str(report_path)
        result["reporting_status"] = "success"
        result["reporting_error"] = None

    except Exception as error:
        result.setdefault("dashboard_status", "failed")
        result["dashboard_error"] = str(error)
        result["report_path"] = None
        result["reporting_status"] = "failed"
        result["reporting_error"] = str(error)

    return result


# ==========================================================
# 3. GENERAL HELPER FUNCTIONS
# ==========================================================

def format_number(value, column_name=""):

    if pd.isna(value):
        return "N/A"

    value = float(value)
    name = str(column_name).lower()

    currency = "₹" if "inr" in name else ""

    if currency:

        if abs(value) >= 10_000_000:
            return f"{currency}{value / 10_000_000:,.2f} Cr"

        if abs(value) >= 100_000:
            return f"{currency}{value / 100_000:,.2f} L"

    if abs(value) >= 1_000_000_000:
        return f"{currency}{value / 1_000_000_000:,.2f}B"

    if abs(value) >= 1_000_000:
        return f"{currency}{value / 1_000_000:,.2f}M"

    if abs(value) >= 1_000:
        return f"{currency}{value / 1_000:,.2f}K"

    return f"{currency}{value:,.2f}"


def detect_dashboard_title(df):

    columns = {
        str(col).lower()
        for col in df.columns
    }

    if columns.intersection({
        "employee", "employee_id", "employee_name",
        "attrition", "department", "job_role",
        "monthly_salary_inr", "hire_date"
    }):

        return "HR Analytics & Workforce Attrition Dashboard"

    if columns.intersection({
        "sales", "product", "quantity", "profit",
        "order_date", "customer"
    }):

        return "Retail Sales Analytics Dashboard"

    if columns.intersection({
        "ticket", "incident", "priority",
        "resolution", "technician"
    }):

        return "IT Service Desk Analytics Dashboard"

    return "Data Analytics Dashboard"


# ==========================================================
# 4. SLICER FUNCTIONS
# ==========================================================

def get_slicer_type(df, column, configured_type=None):

    name = str(column).lower()

    configured_type = str(
        configured_type or ""
    ).lower()

    if (
        configured_type in ["date", "datetime"]
        or pd.api.types.is_datetime64_any_dtype(df[column])
        or "date" in name
        or "time" in name
    ):

        return "date"

    if (
        configured_type in ["numeric", "number", "range"]
        or pd.api.types.is_numeric_dtype(df[column])
    ):

        return "numeric"

    return "categorical"


def render_slicers(df, slicer_rules):

    filters = {}

    if len(slicer_rules) != 2:

        st.error(
            "Dashboard must contain exactly 2 slicers."
        )

        return None

    col1, col2 = st.columns(2)

    for index, (container, rule) in enumerate(
        zip([col1, col2], slicer_rules)
    ):

        column = rule.get("column")

        label = rule.get(
            "label",
            f"Filter {index + 1}"
        )

        if not column or column not in df.columns:

            with container:
                st.warning(
                    f"Slicer column '{column}' is unavailable."
                )

            continue

        slicer_type = get_slicer_type(
            df,
            column,
            rule.get("type")
        )

        widget_key = (
            f"dashboard_slicer_{index}_"
            f"{st.session_state['dashboard_reset']}"
        )

        with container:

            if slicer_type == "categorical":

                options = sorted(
                    df[column]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if not options:
                    st.warning(
                        f"No values available in {column}."
                    )
                    continue

                selected = st.multiselect(
                    label,
                    options=options,
                    default=[],
                    key=widget_key,
                    placeholder="All"
                )

                if selected:
                    filters[column] = selected

            elif slicer_type == "numeric":

                values = pd.to_numeric(
                    df[column],
                    errors="coerce"
                ).dropna()

                if values.empty:
                    continue

                minimum = float(values.min())
                maximum = float(values.max())

                if minimum == maximum:

                    st.metric(
                        label,
                        format_number(minimum, column)
                    )

                    continue

                selected_range = st.slider(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=(minimum, maximum),
                    key=widget_key
                )

                if selected_range != (minimum, maximum):
                    filters[column] = selected_range

            elif slicer_type == "date":

                dates = pd.to_datetime(
                    df[column],
                    errors="coerce"
                ).dropna()

                if dates.empty:
                    continue

                minimum = dates.min().date()
                maximum = dates.max().date()

                selected_dates = st.date_input(
                    label,
                    value=(minimum, maximum),
                    min_value=minimum,
                    max_value=maximum,
                    key=widget_key
                )

                if (
                    isinstance(selected_dates, (tuple, list))
                    and len(selected_dates) == 2
                    and selected_dates != (minimum, maximum)
                ):

                    filters[column] = {
                        "start": selected_dates[0],
                        "end": selected_dates[1]
                    }

    return filters


# ==========================================================
# 5. KPI CARDS
# ==========================================================

def render_kpis(kpis):

    if len(kpis) != 3:

        st.error(
            "Dashboard must contain exactly 3 KPI cards."
        )

        return

    default_colors = [
        "#2563EB",
        "#059669",
        "#D97706"
    ]

    columns = st.columns(3)

    for index, (container, kpi) in enumerate(
        zip(columns, kpis)
    ):

        title = kpi.get(
            "title",
            f"KPI {index + 1}"
        )

        value = kpi.get("value", 0)

        column_name = kpi.get("column", "")

        formatted_value = format_number(
            value,
            column_name
        )

        color = kpi.get(
            "color",
            default_colors[index]
        )

        safe_color = html.escape(
            str(color),
            quote=True
        )

        safe_title = html.escape(str(title))
        safe_value = html.escape(str(formatted_value))

        card_html = textwrap.dedent(f"""
            <div style="
                background: linear-gradient(145deg, #242424, #1d1d1d);
                border: 1px solid rgba(255,255,255,0.08);
                border-top: 4px solid {safe_color};
                border-radius: 14px;
                padding: 22px;
                min-height: 145px;
                box-shadow: 0 5px 18px rgba(0,0,0,0.16);
            ">
                <div style="
                    color: #c9c9c9;
                    font-size: 14px;
                    font-weight: 600;
                    margin-bottom: 18px;
                ">
                    {safe_title}
                </div>

                <div style="
                    color: {safe_color};
                    font-size: 32px;
                    font-weight: 750;
                    line-height: 1.2;
                ">
                    {safe_value}
                </div>
            </div>
        """)

        with container:

            st.html(card_html)

            description = kpi.get(
                "description",
                ""
            )

            if description:
                st.caption(description)


# ==========================================================
# 6. CHART SELECTION HELPERS
# ==========================================================

def extract_selected_categories(event, chart_data):

    selected_values = []

    if event is None:
        return selected_values

    try:
        points = event.selection.points
    except AttributeError:
        return selected_values

    for point in points:

        point_index = point.get("point_index")

        if (
            point_index is not None
            and 0 <= point_index < len(chart_data)
            and "_filter_values" in chart_data.columns
        ):

            values = chart_data.iloc[
                point_index
            ]["_filter_values"]

            if isinstance(values, (list, tuple, set)):

                selected_values.extend(
                    str(value) for value in values
                )

                continue

        custom_data = point.get("customdata")

        if custom_data is not None:

            if (
                isinstance(custom_data, (list, tuple))
                and len(custom_data) > 0
            ):

                first_value = custom_data[0]

                if isinstance(
                    first_value,
                    (list, tuple, set)
                ):

                    selected_values.extend(
                        str(value) for value in first_value
                    )

                else:
                    selected_values.append(
                        str(first_value)
                    )

    return sorted(set(selected_values))


def update_chart_selection(
    chart_index,
    column,
    selected_values
):

    chart_filters = st.session_state[
        "dashboard_chart_filters"
    ]

    if selected_values:

        new_filter = {
            column: sorted(set(selected_values))
        }

        if chart_filters.get(chart_index) != new_filter:

            chart_filters[chart_index] = new_filter

            st.session_state[
                "dashboard_chart_filters"
            ] = chart_filters

            st.rerun()

    else:

        if chart_index in chart_filters:

            del chart_filters[chart_index]

            st.session_state[
                "dashboard_chart_filters"
            ] = chart_filters

            st.rerun()


# ==========================================================
# 7. CHART RENDERING
# ==========================================================

def render_chart(chart_item, index):

    rule = chart_item["chart_rule"]
    data = chart_item["chart_data"]

    chart_type = rule.get("chart_type")

    title = rule.get(
        "title",
        f"Chart {index + 1}"
    )

    x = rule.get("x_column")
    y = rule.get("y_column")

    color = rule.get(
        "color",
        "#2563EB"
    )

    if data is None or data.empty:

        st.warning(
            f"No data available for {title}."
        )

        return

    x_label = rule.get("x_axis_title") or str(x)

    y_label = rule.get("y_axis_title") or (
        str(y) if y else "Number of Records"
    )

    supports_selection = chart_type in ["bar", "pie"]

    # BAR

    if chart_type == "bar":

        value_column = y if y else "count"

        fig = px.bar(
            data,
            x=x,
            y=value_column,
            title=title,
            custom_data=["_filter_values"],
            color_discrete_sequence=[color]
        )

        fig.update_traces(
            hovertemplate=(
                f"{html.escape(x_label)}: %{{x}}<br>"
                f"{html.escape(y_label)}: %{{y:,.2f}}"
                "<extra></extra>"
            )
        )

    # PIE

    elif chart_type == "pie":

        value_column = y if y else "count"

        fig = px.pie(
            data,
            names=x,
            values=value_column,
            title=title,
            custom_data=["_filter_values"],
            hole=0.35
        )

        fig.update_traces(
            hovertemplate=(
                f"{html.escape(x_label)}: %{{label}}<br>"
                f"{html.escape(y_label)}: %{{value:,.2f}}<br>"
                "Percentage: %{percent}"
                "<extra></extra>"
            )
        )

    # LINE

    elif chart_type == "line":

        value_column = y if y else "count"

        fig = px.line(
            data,
            x=x,
            y=value_column,
            title=title,
            markers=True,
            line_shape="linear",
            color_discrete_sequence=[color]
        )

        fig.update_traces(
            line=dict(width=2.5),
            marker=dict(size=6),
            hovertemplate=(
                f"{html.escape(x_label)}: %{{x}}<br>"
                f"{html.escape(y_label)}: %{{y:,.2f}}"
                "<extra></extra>"
            )
        )

    # HISTOGRAM

    elif chart_type == "histogram":

        fig = px.histogram(
            data,
            x=x,
            title=title,
            color_discrete_sequence=[color]
        )

        fig.update_traces(
            hovertemplate=(
                f"{html.escape(x_label)}: %{{x}}<br>"
                "Number of Records: %{y}"
                "<extra></extra>"
            )
        )

    # SCATTER

    elif chart_type == "scatter":

        fig = px.scatter(
            data,
            x=x,
            y=y,
            title=title,
            color_discrete_sequence=[color]
        )

        fig.update_traces(
            hovertemplate=(
                f"{html.escape(x_label)}: %{{x}}<br>"
                f"{html.escape(y_label)}: %{{y}}"
                "<extra></extra>"
            )
        )

    # BOX

    elif chart_type == "box":

        fig = px.box(
            data,
            x=x,
            y=y,
            title=title,
            color_discrete_sequence=[color]
        )

    # AREA

    elif chart_type == "area":

        value_column = y if y else "count"

        fig = px.area(
            data,
            x=x,
            y=value_column,
            title=title,
            color_discrete_sequence=[color]
        )

        fig.update_traces(
            hovertemplate=(
                f"{html.escape(x_label)}: %{{x}}<br>"
                f"{html.escape(y_label)}: %{{y:,.2f}}"
                "<extra></extra>"
            )
        )

    # VIOLIN

    elif chart_type == "violin":

        fig = px.violin(
            data,
            x=x,
            y=y,
            title=title,
            box=True,
            points="outliers",
            color_discrete_sequence=[color]
        )

    # HEATMAP

    elif chart_type == "heatmap":

        fig = px.imshow(
            data,
            text_auto=".2f",
            aspect="auto",
            title=title,
            color_continuous_scale="Blues"
        )

    else:

        st.warning(
            f"Unsupported chart type: {chart_type}"
        )

        return

    # AXIS TITLES

    if chart_type != "pie":

        fig.update_xaxes(
            title_text=x_label,
            title_font=dict(size=14),
            tickfont=dict(size=11),
            automargin=True
        )

        fig.update_yaxes(
            title_text=y_label,
            title_font=dict(size=14),
            tickfont=dict(size=11),
            automargin=True
        )

    # CHART LAYOUT

    fig.update_layout(
        title_x=0.02,
        title_font=dict(size=18),
        height=410,
        margin=dict(
            l=90,
            r=28,
            t=70,
            b=85
        ),
        hovermode=(
            "x unified" if chart_type == "line"
            else "closest"
        )
    )

    # BAR AND PIE CROSS-FILTERING

    if supports_selection:

        event = st.plotly_chart(
            fig,
            use_container_width=True,
            theme=None,
            key=f"dashboard_chart_{index}",
            on_select="rerun",
            selection_mode="points"
        )

        selected_values = extract_selected_categories(
            event,
            data
        )

        update_chart_selection(
            chart_index=index,
            column=x,
            selected_values=selected_values
        )

    else:

        st.plotly_chart(
            fig,
            use_container_width=True,
            theme=None,
            key=f"dashboard_chart_{index}"
        )


# ==========================================================
# 8. DASHBOARD
# ==========================================================

def render_dashboard(result):

    cleaned_df = result.get("cleaned_df")

    if cleaned_df is None or cleaned_df.empty:

        st.error(
            "Cleaned dataset is not available."
        )

        return

    # USE PRE-GENERATED DASHBOARD RULES

    rules = result.get("dashboard_rules")

    if not rules:

        st.error(
            "Dashboard rules are unavailable. "
            "Check Dashboard Agent execution."
        )

        return

    st.session_state["dashboard_rules"] = rules

    # DASHBOARD TITLE

    dashboard_title = (
        rules.get("dashboard_title")
        or detect_dashboard_title(cleaned_df)
    )

    st.subheader(dashboard_title)

    st.caption(
        "Charts are automatically selected based on your dataset."
    )

    with st.expander("View Generated Dashboard Rules"):
        st.json(rules)

    # SLICERS

    st.subheader("Dashboard Filters")

    filters = render_slicers(
        cleaned_df,
        rules.get("slicers", [])
    )

    if filters is None:
        return

    # RESET ALL FILTERS

    if st.button(
        "Reset All Filters",
        key="reset_all_dashboard_filters"
    ):

        st.session_state["dashboard_chart_filters"] = {}

        st.session_state["dashboard_reset"] += 1

        st.rerun()

    # APPLY CHART CROSS-FILTERS

    chart_filters = st.session_state[
        "dashboard_chart_filters"
    ]

    try:

        # This result is local to the interactive dashboard.
        # It does not overwrite result["dashboard_data"].

        dashboard_result = dashboard_agent.run(
            df=cleaned_df,
            dashboard_rules=rules,
            filters=filters,
            chart_filters=chart_filters
        )

        dashboard_data = dashboard_result["dashboard_data"]

    except Exception as error:

        st.error(
            f"Dashboard calculation failed: {error}"
        )

        return

    if dashboard_data["status"] == "empty":

        st.warning(
            "No records match the selected filters."
        )

        return

    # KPI CARDS

    st.subheader("Dashboard KPIs")

    render_kpis(
        dashboard_data["kpis"]
    )

    # DASHBOARD CHARTS

    st.subheader("Dashboard Charts")

    charts = dashboard_data["charts"]

    if len(charts) != 4:

        st.error(
            "Dashboard must contain exactly 4 charts."
        )

        return

    for index in range(0, 4, 2):

        col1, col2 = st.columns(2)

        with col1:

            render_chart(
                charts[index],
                index
            )

        with col2:

            render_chart(
                charts[index + 1],
                index + 1
            )

    # VIEW FILTERED DATASET

    with st.expander("View Filtered Dataset"):

        filtered_df = dashboard_data["filtered_df"]

        st.write(
            f"Total records: {len(filtered_df):,}"
        )

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        st.download_button(
            label="Download Filtered Dataset",
            data=filtered_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="filtered_dataset.csv",
            mime="text/csv",
            key="download_filtered_dataset"
        )




# ==========================================================
# 9. APPLICATION TITLE
# ==========================================================

st.title("AI-Powered Multi-Agent Data Analyst")

st.write(
    "Upload your dataset or connect to a SQL database "
    "to perform automated data analysis using multiple AI agents."
)

st.caption(
    "Privacy Notice: Your data stays private. Original dataset records are "
    "processed within the application, with only essential, non-identifiable "
    "information shared externally for AI-powered insights."
)


# ==========================================================
# 10. DATA SOURCE
# ==========================================================

source_type = st.radio(
    "Select Data Source",
    ["File Upload", "SQL Database"],
    horizontal=True
)

if source_type != st.session_state["active_source"]:

    st.session_state["analysis_result"] = None
    st.session_state["uploaded_file_hash"] = None
    st.session_state["database_config"] = None
    st.session_state["database_tables"] = []

    reset_dashboard()

    st.session_state["active_source"] = source_type


# ==========================================================
# 11. FILE UPLOAD
# ==========================================================

if source_type == "File Upload":

    st.subheader("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose your dataset",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        st.success(
            f"File uploaded: {uploaded_file.name}"
        )

        file_hash = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        if file_hash != st.session_state["uploaded_file_hash"]:

            st.session_state["analysis_result"] = None

            st.session_state["uploaded_file_hash"] = file_hash

            reset_dashboard()

        if st.button(
            "Run Analysis",
            key="file_analysis"
        ):

            with st.spinner("Analysis in progress..."):

                try:

                    uploaded_file.seek(0)

                    # RUN LANGGRAPH WORKFLOW

                    result = workflow.invoke({
                        "source_type": "file",
                        "uploaded_file": uploaded_file
                    })

                    # RESET DASHBOARD FILTERS

                    reset_dashboard()

                    # RUN DASHBOARD AND REPORTING
                    # OUTSIDE LANGGRAPH

                    result = prepare_dashboard_and_report(result)

                    st.session_state["analysis_result"] = result

                    if result.get("dashboard_status") == "failed":

                        st.warning(
                            "Dashboard generation failed: "
                            f"{result.get('dashboard_error')}"
                        )

                    if result.get("reporting_status") == "failed":

                        st.warning(
                            "Report generation failed: "
                            f"{result.get('reporting_error')}"
                        )

                    st.success(
                        "Analysis completed successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"Error: {e}"
                    )


# ==========================================================
# 12. SQL DATABASE CONNECTION
# ==========================================================

elif source_type == "SQL Database":

    st.subheader("Connect to SQL Database")

    database_type = st.selectbox(
        "Select Database",
        [
            "PostgreSQL",
            "MySQL",
            "MariaDB",
            "SQL Server",
            "Oracle",
            "SQLite"
        ]
    )

    with st.form("database_connection_form"):

        database_config = {
            "database_type": database_type
        }

        if database_type == "SQLite":

            database_config["database"] = st.text_input(
                "Database File Path",
                placeholder="C:/databases/company.db"
            )

        else:

            col1, col2 = st.columns(2)

            with col1:

                host = st.text_input(
                    "Host",
                    placeholder="localhost"
                )

                username = st.text_input(
                    "Username"
                )

            with col2:

                default_ports = {
                    "PostgreSQL": 5432,
                    "MySQL": 3306,
                    "MariaDB": 3306,
                    "SQL Server": 1433,
                    "Oracle": 1521
                }

                port = st.number_input(
                    "Port",
                    min_value=1,
                    max_value=65535,
                    value=default_ports[database_type]
                )

                password = st.text_input(
                    "Password",
                    type="password"
                )

            database = st.text_input(
                "Database Name / Service Name"
            )

            database_config.update({
                "username": username,
                "password": password,
                "host": host,
                "port": int(port),
                "database": database
            })

        connect_button = st.form_submit_button(
            "Connect to Database"
        )

        if connect_button:

            try:

                if database_type == "SQLite":

                    if not database_config["database"].strip():

                        raise ValueError(
                            "Enter the SQLite database file path."
                        )

                else:

                    required_fields = [
                        database_config["host"],
                        database_config["username"],
                        database_config["password"],
                        database_config["database"]
                    ]

                    if not all(required_fields):

                        raise ValueError(
                            "Please fill in all connection details."
                        )

                with st.spinner("Connecting to database..."):

                    engine = create_database_engine(
                        **database_config
                    )

                    try:

                        tables = get_database_tables(engine)

                    finally:

                        engine.dispose()

                    st.session_state["database_config"] = database_config

                    st.session_state["database_tables"] = tables

                    st.session_state["analysis_result"] = None

                    reset_dashboard()

                st.success(
                    "Database connected successfully!"
                )

            except Exception as e:

                st.session_state["database_config"] = None

                st.session_state["database_tables"] = []

                st.error(
                    f"Database connection failed: {e}"
                )

    # TABLE SELECTION

    if (
        st.session_state["database_config"] is not None
        and st.session_state["database_tables"]
    ):

        st.subheader("Select Database Table")

        selected_table = st.selectbox(
            "Choose a table",
            st.session_state["database_tables"]
        )

        if st.button(
            "Load Data & Run Analysis",
            key="database_analysis"
        ):

            engine = None

            try:

                with st.spinner(
                    "Loading database table and running analysis..."
                ):

                    config = st.session_state["database_config"]

                    engine = create_database_engine(
                        **config
                    )

                    quoted_table = (
                        engine.dialect.identifier_preparer.quote(
                            selected_table
                        )
                    )

                    query = f"SELECT * FROM {quoted_table}"

                    engine.dispose()
                    engine = None

                    # RUN LANGGRAPH WORKFLOW

                    result = workflow.invoke({
                        "source_type": "database",
                        "database_config": config,
                        "sql_query": query
                    })

                    # RESET DASHBOARD FILTERS

                    reset_dashboard()

                    # RUN DASHBOARD AND REPORTING
                    # OUTSIDE LANGGRAPH

                    result = prepare_dashboard_and_report(result)

                    st.session_state["analysis_result"] = result

                    if result.get("dashboard_status") == "failed":

                        st.warning(
                            "Dashboard generation failed: "
                            f"{result.get('dashboard_error')}"
                        )

                    if result.get("reporting_status") == "failed":

                        st.warning(
                            "Report generation failed: "
                            f"{result.get('reporting_error')}"
                        )

                st.success(
                    "Database analysis completed successfully!"
                )

            except Exception as e:

                st.error(
                    f"Database analysis failed: {e}"
                )

            finally:

                if engine is not None:
                    engine.dispose()


# ==========================================================
# 13. DISPLAY AGENT RESULTS
# ==========================================================

result = st.session_state["analysis_result"]

if result is not None:

    st.title("Data Analysis Results")

    # ------------------------------------------------------
    # 1. DATA VALIDATION
    # ------------------------------------------------------

    with st.expander(
        "1. Data Validation",
        expanded=True
    ):

        st.subheader("Generated Validation Rules")

        st.json(
            result["validation_rules"]
        )

        st.subheader("Validation Summary")

        st.dataframe(
            result["validation_summary"],
            use_container_width=True
        )

    # ------------------------------------------------------
    # 2. DATA CLEANING
    # ------------------------------------------------------

    with st.expander("2. Data Cleaning"):

        st.subheader("Generated Cleaning Rules")

        st.json(
            result["cleaning_rules"]
        )

        st.subheader("Cleaning Summary")

        st.dataframe(
            result["cleaning_summary"],
            use_container_width=True
        )

    # ------------------------------------------------------
    # 3. DATA ANALYSIS
    # ------------------------------------------------------

    with st.expander("3. Data Analysis"):

        st.subheader("Generated Analysis Rules")

        st.json(
            result["analysis_rules"]
        )

        st.subheader("Analysis Summary")

        st.dataframe(
            result["analysis_summary"],
            use_container_width=True,
            hide_index=True
        )

        analysis_results = result.get(
            "analysis_results",
            {}
        )

        for analysis_name, analysis_result in analysis_results.items():

            with st.expander(analysis_name):

                if isinstance(analysis_result, pd.DataFrame):

                    st.dataframe(
                        analysis_result.head(50),
                        use_container_width=True
                    )

                elif isinstance(analysis_result, pd.Series):

                    st.dataframe(
                        analysis_result.head(50).to_frame(),
                        use_container_width=True
                    )

                else:

                    st.write(analysis_result)

    # ------------------------------------------------------
    # 4. DATA PREPROCESSING
    # ------------------------------------------------------

    with st.expander("4. Data Preprocessing"):

        st.subheader("Generated Preprocessing Rules")

        st.json(
            result["preprocessing_rules"]
        )

        st.dataframe(
            result["cleaned_df"].head(20),
            use_container_width=True
        )

    # ------------------------------------------------------
    # 5. DATA VISUALIZATION
    # ------------------------------------------------------

    with st.expander(
        "5. Data Visualization",
        expanded=True
    ):

        st.subheader("Generated Visualization Rules")

        st.json(
            result["visualization_rules"]
        )

        visualizations = result.get(
            "visualizations",
            {}
        )

        for index, (name, fig) in enumerate(visualizations.items()):

            st.subheader(name)

            st.plotly_chart(
                fig,
                use_container_width=True,
                theme=None,
                key=f"agent_chart_{index}"
            )

    # ------------------------------------------------------
    # 6. DASHBOARD AGENT
    # ------------------------------------------------------

    with st.expander(
        "6. Dashboard Agent",
        expanded=True
    ):

        if result.get("dashboard_status") == "failed":

            st.error(
                result.get(
                    "dashboard_error",
                    "Dashboard generation failed."
                )
            )

        else:

            render_dashboard(result)

    # ------------------------------------------------------
    # 7. REPORTING
    # ------------------------------------------------------

    with st.expander("7. Reporting"):
        report_path = st.session_state.get("report_path") or result.get("report_path")
        if report_path and Path(report_path).exists():
            st.success("Report generated successfully!")
            with open(report_path, "rb") as report_file:
                report_data = report_file.read()
            st.download_button(
                label="📥 Download Analysis Report",
                data=report_data,
                file_name="Data_Analysis_Report.html",
                mime="text/html",
                key="download_report"
            )
        else:
            reporting_status = result.get("reporting_status")
            reporting_error = result.get("reporting_error")
            if reporting_status == "failed":
                st.error(f"Report generation failed: {reporting_error or 'Unknown error'}")
            else:
                st.info("The report will be available here automatically after analysis completes.")


# ==========================================================
# 14. EMPTY STATE
# ==========================================================

else:

    st.info(
        "Upload a CSV/Excel file or connect to a SQL database "
        "to get started."
    )
