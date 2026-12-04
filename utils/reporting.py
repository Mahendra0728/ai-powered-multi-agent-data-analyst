from pathlib import Path
from html import escape
import hashlib
import json

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.gemini_utils import generate_response


# ==========================================================
# 1. GENERAL HELPERS
# ==========================================================

def _json_safe(value):
    """Convert pandas, NumPy and Plotly values into JSON-compatible Python values."""

    if isinstance(value, pd.DataFrame):
        return {
            "type": "DataFrame",
            "rows": len(value),
            "columns": list(map(str, value.columns)),
            "data": value.head(50).to_dict(orient="records"),
            "missing_values": value.isna().sum().to_dict()
        }

    if isinstance(value, pd.Series):
        return {
            "type": "Series",
            "name": value.name if value.name is not None else "Unnamed series",
            "data": value.head(50).to_dict()
        }

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, pd.Timestamp):
        return str(value)

    # NumPy arrays and similar array objects.
    if hasattr(value, "tolist") and callable(value.tolist):
        return _json_safe(value.tolist())

    # NumPy scalar values.
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except Exception:
            pass

    # Convert pandas/NumPy missing scalar values to JSON null.
    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, float) and pd.isna(value):
        return None

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def _table_html(data, max_rows=50):

    if data is None:
        return "<p class='muted'>No data supplied.</p>"

    if isinstance(data, pd.Series):
        data = data.rename_axis("Metric").reset_index(name="Value")

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    if data.empty:
        return "<p class='muted'>No records available.</p>"

    display = data.head(max_rows).copy()

    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: (
                    f"{value:,.2f}"
                    if pd.notna(value) and isinstance(value, float)
                    else f"{value:,}"
                    if pd.notna(value) and isinstance(value, int)
                    else value
                )
            )

    table = display.to_html(
        index=False,
        border=0,
        classes="data-table",
        escape=True,
        na_rep="N/A"
    )

    return f"<div class='table-wrap'>{table}</div>"


def _generic_html(data, max_rows=50, insights=None, path=""):
    """Render nested results without inserting insights at subheading level."""

    if data is None:
        return "<p class='muted'>No data supplied.</p>"

    if isinstance(data, pd.DataFrame):

        if data.empty:
            return "<p class='muted'>No records available.</p>"

        if "outlier" in path.lower():

            preview = _table_html(data.head(5), max_rows=5)
            full_table = _table_html(data, max_rows=len(data))

            return (
                f"<p class='muted'>These are complete dataset rows containing detected outlier values. "
                f"Showing 5 of {len(data):,} records.</p>"
                f"{preview}<details class='full-data-details'>"
                "<summary>View all complete outlier records</summary>"
                f"{full_table}</details>"
            )

        return _table_html(data, max_rows=max_rows)

    if isinstance(data, pd.Series):
        series_name = data.name if data.name is not None else "Value"
        return _table_html(data.rename(series_name), max_rows=max_rows)

    if isinstance(data, dict):

        if not data:
            return "<p class='muted'>No results available.</p>"

        output = []

        for key, value in data.items():

            key_text = str(key).replace("_", " ").title()
            child_path = f"{path} - {key_text}" if path else key_text

            content = _generic_html(
                value,
                max_rows=max_rows,
                path=child_path
            )

            output.append(
                f"<div class='analysis-item'><h3>{escape(key_text)}</h3>{content}</div>"
            )

        return "".join(output)

    if isinstance(data, (list, tuple)):

        if not data:
            return "<p class='muted'>No records available.</p>"

        if all(isinstance(item, dict) for item in data):
            return _table_html(pd.DataFrame(data), max_rows=max_rows)

        items = "".join(
            f"<li>{escape(str(item))}</li>"
            for item in data
        )

        return f"<ul class='finding-list'>{items}</ul>"

    return f"<div class='scalar-result'>{escape(str(data))}</div>"


def _section_html(title, content, insights):

    heading = escape(
        str(title).replace("_", " ").title()
    )

    insight_html = _insights_html(insights)

    return f"""
    <div class="analysis-item">
        <h3>{heading}</h3>
        {content}
        {insight_html}
    </div>
    """


# ==========================================================
# 2. DATA SECTION HTML
# ==========================================================

def _dataset_overview(df, cleaned_df):

    metrics = pd.DataFrame([
        ("Original rows", len(df)),
        ("Cleaned rows", len(cleaned_df)),
        ("Original columns", df.shape[1]),
        ("Cleaned columns", cleaned_df.shape[1]),
        ("Rows removed", len(df) - len(cleaned_df)),
        (
            "Original memory (MB)",
            round(df.memory_usage(deep=True).sum() / 1024**2, 2)
        ),
        (
            "Cleaned memory (MB)",
            round(cleaned_df.memory_usage(deep=True).sum() / 1024**2, 2)
        )
    ], columns=["Metric", "Value"])

    return _table_html(metrics)


def _data_profiling_html(df, profile_results):

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values,
        "Missing (%)": (
            missing.values / len(df) * 100
        ).round(2)
    })

    overview = pd.DataFrame([
        ("Total records", len(df)),
        ("Total columns", df.shape[1]),
        ("Duplicate rows", int(df.duplicated().sum())),
        ("Columns with missing values", int((df.isna().sum() > 0).sum())),
        ("Complete rows", int((~df.isna().any(axis=1)).sum()))
    ], columns=["Metric", "Value"])

    return (
        "<h3>Profiling Overview</h3>"
        + _table_html(overview)
        + "<h3>Missing Value Analysis</h3>"
        + _table_html(missing_df)
        + "<h3>Agent Profiling Results</h3>"
        + _generic_html(profile_results)
    )


def _validation_html(validation_summary):
    return _generic_html(validation_summary)


def _cleaning_html(cleaning_summary):
    return _generic_html(cleaning_summary)


def _analysis_html(analysis_summary, analysis_results=None):

    if isinstance(analysis_results, dict) and analysis_results:

        output = []

        for name, result in analysis_results.items():

            output.append(
                _section_html(
                    name,
                    _generic_html(result),
                    []
                )
            )

        return "".join(output)

    return _generic_html(analysis_summary)


def _preprocessing_html(preprocessing_rules):

    if not preprocessing_rules:
        return "<p class='muted'>No preprocessing transformations were generated.</p>"

    if isinstance(preprocessing_rules, dict):

        rows = []

        for new_column, rule in preprocessing_rules.items():

            if isinstance(rule, dict):
                rows.append({
                    "New Column": new_column,
                    "Source Column": rule.get("source_column", "N/A"),
                    "Operation": rule.get("operation", "N/A")
                })

            else:
                rows.append({
                    "New Column": new_column,
                    "Source Column": "N/A",
                    "Operation": str(rule)
                })

        return _table_html(pd.DataFrame(rows))

    return _generic_html(preprocessing_rules)


# ==========================================================
# 3. VISUALIZATION HTML
# ==========================================================

def _charts_html(visualizations, insights_by_heading):

    if not isinstance(visualizations, dict) or not visualizations:
        return "<p class='muted'>No visualizations supplied.</p>"

    output = []

    for name, figure in visualizations.items():

        title = str(name).replace("_", " ").title()

        try:

            figure.update_layout(
                template="plotly_white",
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            chart_html = figure.to_html(
                full_html=False,
                include_plotlyjs="cdn" if not output else False,
                config={
                    "responsive": True,
                    "displaylogo": False
                }
            )

            output.append(
                f"""
                <div class="chart-container">
                    <h3>{escape(title)}</h3>
                    {chart_html}
                    {_insights_html(insights_by_heading.get(title, []))}
                </div>
                """
            )

        except Exception as error:

            output.append(
                f"""
                <div class="chart-container">
                    <h3>{escape(title)}</h3>
                    <p class="warning-text">
                        Chart could not be rendered: {escape(str(error))}
                    </p>
                </div>
                """
            )

    return "".join(output)


# ==========================================================
# 5. PREPARE VISUALIZATION DATA FOR GEMINI
# ==========================================================

def _chart_values_summary(values, sample_limit=100):
    """Summarise a chart array without losing its numeric distribution."""

    if values is None:
        return None

    values = _json_safe(values)

    if not isinstance(values, list):
        return values

    summary = {
        "count": len(values),
        "sample_values": values[:sample_limit]
    }

    if not values:
        return summary

    numeric = pd.to_numeric(
        pd.Series(values),
        errors="coerce"
    ).dropna()

    if not numeric.empty:
        summary["numeric_summary"] = {
            "valid_count": int(numeric.count()),
            "min": float(numeric.min()),
            "max": float(numeric.max()),
            "mean": float(numeric.mean()),
            "median": float(numeric.median()),
            "q1": float(numeric.quantile(0.25)),
            "q3": float(numeric.quantile(0.75)),
            "standard_deviation": (
                float(numeric.std()) if len(numeric) > 1 else 0.0
            )
        }
    else:
        counts = pd.Series(values, dtype="object").value_counts(dropna=False)
        summary["category_counts"] = {
            str(key): int(count)
            for key, count in counts.head(20).items()
        }

    return summary


def _visualization_summary(visualizations):
    """
    Extract readable evidence from Plotly traces.

    Uses the trace properties directly instead of relying only on
    figure.to_dict(), which may encode NumPy arrays in a binary format.
    """

    output = {}

    if not isinstance(visualizations, dict):
        return output

    for name, figure in visualizations.items():

        try:
            traces = []

            for trace_index, trace in enumerate(figure.data, start=1):

                trace_info = {
                    "trace_number": trace_index,
                    "trace_type": getattr(trace, "type", None),
                    "trace_name": getattr(trace, "name", None),
                    "orientation": getattr(trace, "orientation", None),
                }

                for axis_name in ("x", "y", "z", "values", "labels"):
                    raw_values = getattr(trace, axis_name, None)

                    if raw_values is not None:
                        trace_info[axis_name] = _chart_values_summary(
                            raw_values
                        )

                # Include histogram configuration where applicable.
                for setting in ("histfunc", "histnorm", "nbinsx", "nbinsy"):
                    setting_value = getattr(trace, setting, None)
                    if setting_value is not None:
                        trace_info[setting] = _json_safe(setting_value)

                # Include boxplot configuration where applicable.
                for setting in ("boxpoints", "quartilemethod"):
                    setting_value = getattr(trace, setting, None)
                    if setting_value is not None:
                        trace_info[setting] = _json_safe(setting_value)

                traces.append(trace_info)

            layout = figure.layout

            output[str(name)] = {
                "chart_name": str(name),
                "chart_title": getattr(layout.title, "text", None),
                "chart_type": (
                    traces[0].get("trace_type")
                    if traces else "unknown"
                ),
                "xaxis_title": getattr(layout.xaxis.title, "text", None),
                "yaxis_title": getattr(layout.yaxis.title, "text", None),
                "trace_count": len(traces),
                "traces": traces
            }

        except Exception as exc:
            output[str(name)] = {
                "chart_name": str(name),
                "extraction_error": f"{type(exc).__name__}: {exc}",
                "figure_description": str(figure)[:3000]
            }

    return output


# ==========================================================
# 6. BUILD INDIVIDUAL REPORT RESULT INPUTS
# ==========================================================

def _build_report_insight_inputs(
    df, cleaned_df, profile_results, validation_summary, cleaning_summary,
    analysis_summary, analysis_results, preprocessing_rules, visualizations,
    dashboard_rules, dashboard_data
):
    """Build one evidence bundle per main report section (not per subheading)."""

    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]

    profiling = {
        "row_count": len(df),
        "column_count": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "complete_rows": int((~df.isna().any(axis=1)).sum()),
        "missing_values_by_column": missing.to_dict(),
        "missing_percent_by_column": (
            df.isna().mean().mul(100).round(2)[missing.index]
        ).to_dict(),
        "agent_profile_results": _json_safe(profile_results),
    }

    analysis = {
        "analysis_summary": _json_safe(analysis_summary),
        "analysis_results": _json_safe(analysis_results),
    }

    visualization = _visualization_summary(visualizations)

    dashboard = {
        "kpis": (
            _json_safe(dashboard_data.get("kpis", []))
            if isinstance(dashboard_data, dict) else []
        ),
        "slicers": (
            _json_safe(dashboard_rules.get("slicers", []))
            if isinstance(dashboard_rules, dict) else []
        ),
        "charts": (
            _json_safe(dashboard_data.get("charts", []))
            if isinstance(dashboard_data, dict) else []
        ),
        "required_layout": {
            "kpi_cards": 3,
            "slicers": 2,
            "charts": 4
        },
    }

    return {
        "Executive Summary": {
            "original_rows": len(df),
            "cleaned_rows": len(cleaned_df),
            "rows_removed": len(df) - len(cleaned_df),
            "original_columns": df.shape[1],
            "cleaned_columns": cleaned_df.shape[1],
            "original_duplicate_rows": int(df.duplicated().sum()),
            "cleaned_duplicate_rows": int(cleaned_df.duplicated().sum()),
            "original_missing_cells": int(df.isna().sum().sum()),
            "cleaned_missing_cells": int(cleaned_df.isna().sum().sum()),
        },

        "Dataset Overview": {
            "original_shape": list(df.shape),
            "cleaned_shape": list(cleaned_df.shape),
            "original_columns": list(map(str, df.columns)),
            "cleaned_columns": list(map(str, cleaned_df.columns)),
            "original_memory_mb": round(
                df.memory_usage(deep=True).sum() / 1024**2, 2
            ),
            "cleaned_memory_mb": round(
                cleaned_df.memory_usage(deep=True).sum() / 1024**2, 2
            ),
        },

        "Data Profiling": profiling,
        "Data Validation": _json_safe(validation_summary),
        "Data Cleaning": _json_safe(cleaning_summary),
        "Data Analysis": analysis,
        "Data Preprocessing": _json_safe(preprocessing_rules),
        "Data Visualization": _json_safe(visualization),
        "Dashboard": dashboard,
    }

# ==========================================================
# 7. GEMINI RESPONSE HELPERS
# ==========================================================

def _extract_json_object(response):
    """Extract a JSON object from a plain or fenced Gemini response."""

    import re

    text = str(response).strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)

    except json.JSONDecodeError:

        first = text.find("{")
        last = text.rfind("}")

        if first < 0 or last <= first:
            raise ValueError(
                "Gemini response did not contain a JSON object."
            )

        parsed = json.loads(text[first:last + 1])

    if not isinstance(parsed, dict):
        raise ValueError(
            "Gemini response JSON must be an object."
        )

    return parsed


def _compact_json(value, max_chars=18000):
    """Keep Gemini prompts within a reasonable size."""

    text = json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        default=str,
        allow_nan=False
    )

    if len(text) <= max_chars:
        return text

    return (
        text[:max_chars]
        + " ... [input truncated to fit analysis limit]"
    )


def _call_gemini_json(prompt, cache_key, attempts=2):
    """Call Gemini and validate that its response is JSON."""

    errors = []

    for attempt in range(attempts):

        try:

            response = generate_response(
                prompt,
                cache_key=f"{cache_key}-attempt-{attempt + 1}"
            )

            if not response or not str(response).strip():
                raise ValueError(
                    "Gemini returned an empty response."
                )

            return _extract_json_object(response)

        except Exception as exc:

            errors.append(
                f"Attempt {attempt + 1}: "
                f"{type(exc).__name__}: {exc}"
            )

    raise RuntimeError("; ".join(errors))


# ==========================================================
# 8. GENERAL REPORT SECTION INSIGHTS
# ==========================================================

def _generate_section_insight(section_name, section_data):

    prompt = f"""You are a senior data analyst interpreting one report section.

SECTION:
{section_name}

EVIDENCE (the only source of truth):
{_compact_json(section_data)}

TASK:
Generate 3-6 detailed and distinct analytical insights when the
evidence supports them.

Consider the complete section, including nested subsections and tables.

Prioritise:
- Quantified patterns
- Percentages and comparisons
- Data quality risks
- Analytical limitations
- Practical next steps where justified

RULES:
1. Use only the supplied evidence.
2. Quote exact values when available.
3. Show calculations only when directly derivable.
4. Distinguish observations from possible explanations.
5. Do not invent causation, correlations, trends, or business impact.
6. Do not invent benchmarks or unsupported recommendations.
7. Do not simply repeat headings or describe tables.
8. Return fewer insights if the evidence is insufficient.

Return ONLY JSON:

{{"insights": ["Insight 1", "Insight 2"]}}
"""

    key = hashlib.sha256(
        (section_name + prompt).encode("utf-8")
    ).hexdigest()

    result = _call_gemini_json(
        prompt,
        key
    )

    items = result.get("insights")

    if not isinstance(items, list):
        raise ValueError(
            f"Gemini returned an invalid insights list for {section_name}."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in items
    ):
        raise ValueError(
            f"Gemini returned invalid insight text for {section_name}."
        )

    return [item.strip() for item in items]


# ==========================================================
# 9. INDIVIDUAL VISUALIZATION INSIGHTS
# ==========================================================

def _generate_visualization_insights(visualizations):
    """
    Generate separate Gemini insights for each Plotly chart.

    Each chart receives its own evidence and Gemini request.
    Maximum of 3 insights per chart.
    """

    visualization_insights = {}
    errors = {}

    if not isinstance(visualizations, dict):
        return visualization_insights, errors

    for chart_name, figure in visualizations.items():

        try:

            # Extract evidence for this chart only.
            chart_evidence = _visualization_summary({
                chart_name: figure
            })

            chart_data = chart_evidence.get(
                str(chart_name),
                {}
            )

            # Do not ask Gemini to analyse an empty chart.
            if not chart_data or chart_data.get("extraction_error"):

                raise ValueError(
                    "Could not extract usable chart evidence."
                )

            if not chart_data.get("traces"):

                raise ValueError(
                    "This chart contains no Plotly traces."
                )

            prompt = f"""You are an experienced professional data analyst.

You are analysing ONE individual chart from a data analysis report.

CHART NAME:
{chart_name}

CHART EVIDENCE:
{_compact_json(chart_data, max_chars=20000)}

YOUR TASK:

Generate up to 3 useful analytical insights about this chart.

Try to generate 2-3 insights if the evidence supports them.
Do not force 3 insights when the chart does not contain enough evidence.

IMPORTANT CHART INTERPRETATION GUIDANCE:

1. For a histogram:
   Analyse the distribution, concentration, spread, skewness,
   and unusual ranges when the supplied values support those findings.

2. For a boxplot:
   Analyse median differences, interquartile ranges, spread,
   and outliers when the supplied evidence supports them.

3. For a bar chart:
   Compare categories, identify the highest and lowest values,
   and calculate meaningful differences when possible.

4. For a scatter plot:
   Describe visible relationships only when the supplied data
   supports the observation.

5. For other chart types:
   Analyse the actual chart values and categories.

STRICT RULES:

- Analyse only the current chart.
- Use only the supplied chart evidence.
- Never invent values or categories.
- Do not assume missing values.
- Do not claim causation.
- Do not claim correlation without supporting evidence.
- Do not make unsupported business recommendations.
- Avoid generic statements.
- Each insight must describe a distinct finding.
- Use numerical values when available.
- If the chart evidence is insufficient, return an empty list.

OUTPUT FORMAT:

Return ONLY valid JSON.

Example:
{{
    "insights": [
        "The distribution is concentrated in the middle salary ranges.",
        "The highest observed salary is greater than the median."
    ]
}}

Do not include markdown or explanations outside the JSON.
"""

            cache_key = hashlib.sha256(
                (
                    "individual-visualization-v2-"
                    + str(chart_name)
                    + prompt
                ).encode("utf-8")
            ).hexdigest()

            result = _call_gemini_json(
                prompt=prompt,
                cache_key=cache_key,
                attempts=2
            )

            items = result.get("insights")

            if not isinstance(items, list):

                raise ValueError(
                    "Gemini response must contain an insights list."
                )

            if not all(
                isinstance(item, str) and item.strip()
                for item in items
            ):

                raise ValueError(
                    "Gemini returned invalid insight text."
                )

            # Keep a maximum of 3 insights.
            cleaned_items = [
                item.strip()
                for item in items
                if item.strip()
            ][:3]

            visualization_insights[chart_name] = cleaned_items

            if not cleaned_items:

                errors[chart_name] = (
                    "Gemini returned an empty insights list. "
                    "Check chart evidence and model response."
                )

        except Exception as exc:

            visualization_insights[chart_name] = []

            errors[chart_name] = (
                f"{type(exc).__name__}: {exc}"
            )

    return visualization_insights, errors


# ==========================================================
# 10. OVERALL REPORT CONCLUSION
# ==========================================================

def _generate_overall_conclusion(section_insights, section_data):

    important_sections = (
        "Executive Summary",
        "Data Profiling",
        "Data Validation",
        "Data Cleaning",
        "Data Analysis",
        "Dashboard"
    )

    key_evidence = {
        key: section_data[key]
        for key in important_sections
        if key in section_data
    }

    prompt = f"""You are writing the final conclusion for a professional data analysis report.

SECTION INSIGHTS:
{_compact_json(section_insights, max_chars=14000)}

KEY REPORT EVIDENCE:
{_compact_json(key_evidence, max_chars=16000)}

TASK:

Write 8-12 distinct substantive findings only where supported.

It is acceptable to return fewer findings if the evidence cannot
support that many.

Each finding should communicate:
- Specific evidence such as values, counts, percentages or comparisons.
- What the evidence means.
- A practical implication or next step where justified.

Include important limitations.

STRICT RULES:

1. Never manufacture correlations.
2. Never invent causal explanations.
3. Never invent business outcomes or statistics.
4. Avoid repeating the same finding.
5. Use only the supplied evidence.

Return ONLY JSON:

{{"findings": ["Finding 1", "Finding 2"]}}
"""

    key = hashlib.sha256(
        ("overall-conclusion-v2" + prompt).encode("utf-8")
    ).hexdigest()

    result = _call_gemini_json(
        prompt,
        key
    )

    items = result.get("findings")

    if not isinstance(items, list):
        raise ValueError(
            "Gemini returned an invalid overall findings list."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in items
    ):
        raise ValueError(
            "Gemini returned invalid overall finding text."
        )

    return [item.strip() for item in items]


# ==========================================================
# 11. GENERATE ALL REPORT SECTION INSIGHTS
# ==========================================================

def _generate_all_report_insights(report_results):

    insights = {}
    errors = {}

    for section_name, section_data in report_results.items():

        # Each visualization is handled separately.
        if section_name == "Data Visualization":
            continue

        try:

            insights[section_name] = _generate_section_insight(
                section_name,
                section_data
            )

            if not insights[section_name]:

                errors[section_name] = (
                    "Gemini returned no supported findings for this section."
                )

        except Exception as exc:

            insights[section_name] = []

            errors[section_name] = (
                f"{type(exc).__name__}: {exc}"
            )

    try:

        conclusion = _generate_overall_conclusion(
            insights,
            report_results
        )

    except Exception as exc:

        conclusion = []

        errors["Overall Report Conclusion"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return {
        "insights": insights,
        "overall_conclusion": conclusion,
        "generation_errors": errors
    }


# ==========================================================
# 12. INSIGHT HTML
# ==========================================================

def _insights_html(items, title="Insights"):

    if not items:
        return ""

    if isinstance(items, str):
        items = [items]

    list_items = "".join(
        f"<li>{escape(str(item))}</li>"
        for item in items
    )

    return f"""
    <div class="insights-box">
        <h3>{escape(title)}</h3>
        <ul class="finding-list">
            {list_items}
        </ul>
    </div>
    """


def _overall_conclusion_html(conclusion):

    if not conclusion:
        return (
            "<p class='muted'>"
            "Overall conclusion could not be generated."
            "</p>"
        )

    return _insights_html(
        conclusion,
        title="Overall Report Conclusion"
    )


# ==========================================================
# 13. MAIN HTML REPORT FUNCTION
# ==========================================================

def generate_html_report(
    df,
    cleaned_df,
    profile_results,
    analysis_summary,
    validation_summary,
    cleaning_summary,
    visualizations,
    output_path,
    analysis_results=None,
    preprocessing_rules=None,
    dashboard_rules=None,
    dashboard_data=None
):

    # ------------------------------------------------------
    # VALIDATE INPUTS
    # ------------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if not isinstance(cleaned_df, pd.DataFrame):
        raise TypeError("cleaned_df must be a pandas DataFrame.")

    if df.empty or cleaned_df.empty:
        raise ValueError(
            "Cannot generate a report from an empty dataset."
        )

    if visualizations is None:
        visualizations = {}

    if not isinstance(visualizations, dict):
        visualizations = {}

    output = Path(output_path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # ------------------------------------------------------
    # BUILD RESULT DATA FOR GEMINI
    # ------------------------------------------------------

    report_results = _build_report_insight_inputs(
        df=df,
        cleaned_df=cleaned_df,
        profile_results=profile_results,
        validation_summary=validation_summary,
        cleaning_summary=cleaning_summary,
        analysis_summary=analysis_summary,
        analysis_results=analysis_results,
        preprocessing_rules=preprocessing_rules,
        visualizations=visualizations,
        dashboard_rules=dashboard_rules,
        dashboard_data=dashboard_data
    )

    # ------------------------------------------------------
    # GENERATE GEMINI INSIGHTS
    # ------------------------------------------------------

    gemini_results = _generate_all_report_insights(
        report_results
    )

    insights = gemini_results["insights"]

    overall_conclusion = gemini_results["overall_conclusion"]

    generation_errors = gemini_results.get(
        "generation_errors",
        {}
    )

    # Generate separate insights for each visualization.
    visualization_insights, visualization_errors = (
        _generate_visualization_insights(visualizations)
    )

    # Add visualization errors to the existing Gemini warning.
    for chart_name, error_message in visualization_errors.items():

        generation_errors[
            f"Visualization - {chart_name}"
        ] = error_message

    gemini_error_html = ""

    if generation_errors:

        error_rows = "".join(
            f"<li><strong>{escape(str(section))}:</strong> "
            f"{escape(str(message))}</li>"
            for section, message in generation_errors.items()
        )

        gemini_error_html = (
            "<div class='gemini-warning'>"
            "<strong>Gemini insight generation was incomplete.</strong> "
            "The following sections have no generated AI insight; "
            "no generic fallback was substituted:"
            f"<ul>{error_rows}</ul></div>"
        )

    if not overall_conclusion:

        overall_conclusion = [
            "Gemini did not produce a validated conclusion. "
            "Review the evidence tables above; no unsupported "
            "conclusion has been generated."
        ]

    # ------------------------------------------------------
    # EXECUTIVE SUMMARY
    # ------------------------------------------------------

    executive_section = (
        _table_html(
            pd.DataFrame([
                ("Original rows", len(df)),
                ("Cleaned rows", len(cleaned_df)),
                ("Original columns", df.shape[1]),
                ("Cleaned columns", cleaned_df.shape[1]),
                ("Rows removed", len(df) - len(cleaned_df))
            ], columns=["Metric", "Value"])
        )
        + _insights_html(
            insights.get("Executive Summary", []),
            title="Executive Summary Insights"
        )
    )

    # ------------------------------------------------------
    # DATASET OVERVIEW
    # ------------------------------------------------------

    overview_section = (
        _dataset_overview(df, cleaned_df)
        + _insights_html(
            insights.get("Dataset Overview", []),
            title="Dataset Overview Insights"
        )
    )

    # ------------------------------------------------------
    # DATA PROFILING
    # ------------------------------------------------------

    profiling_section = (
        "<h3>Profiling Overview</h3>"
        + _table_html(pd.DataFrame([
            ("Total records", len(df)),
            ("Total columns", df.shape[1]),
            ("Duplicate rows", int(df.duplicated().sum())),
            (
                "Columns with missing values",
                int((df.isna().sum() > 0).sum())
            ),
            (
                "Complete rows",
                int((~df.isna().any(axis=1)).sum())
            )
        ], columns=["Metric", "Value"]))

        + "<h3>Missing Value Analysis</h3>"
        + _table_html(
            pd.DataFrame({
                "Column": df.columns,
                "Missing Values": df.isna().sum().values,
                "Missing (%)": (
                    df.isna().mean().mul(100).round(2).values
                )
            })
        )

        + "<h3>Agent Profiling Results</h3>"
        + _generic_html(
            profile_results,
            path="Data Profiling - Agent Results"
        )
        + _insights_html(
            insights.get("Data Profiling", []),
            title="Data Profiling Insights"
        )
    )

    # ------------------------------------------------------
    # DATA VALIDATION
    # ------------------------------------------------------

    validation_section = (
        _validation_html(validation_summary)
        + _insights_html(
            insights.get("Data Validation", []),
            title="Data Validation Insights"
        )
    )

    # ------------------------------------------------------
    # DATA CLEANING
    # ------------------------------------------------------

    cleaning_section = (
        _cleaning_html(cleaning_summary)
        + _insights_html(
            insights.get("Data Cleaning", []),
            title="Data Cleaning Insights"
        )
    )

    # ------------------------------------------------------
    # DATA ANALYSIS
    # ------------------------------------------------------

    analysis_parts = []

    analysis_parts.append(
        "<h3>Analysis Summary</h3>"
    )

    analysis_parts.append(
        _generic_html(analysis_summary)
    )

    if isinstance(analysis_results, dict):

        for name, result in analysis_results.items():

            analysis_parts.append(
                f"<h3>{escape(str(name).replace('_', ' ').title())}</h3>"
            )

            analysis_parts.append(
                _generic_html(result)
            )

    else:

        analysis_parts.append(
            _generic_html(analysis_results)
        )

    analysis_parts.append(
        _insights_html(
            insights.get("Data Analysis", []),
            title="Data Analysis Insights"
        )
    )

    analysis_section = "".join(analysis_parts)

    # ------------------------------------------------------
    # DATA PREPROCESSING
    # ------------------------------------------------------

    preprocessing_section = (
        _preprocessing_html(preprocessing_rules)
        + _insights_html(
            insights.get("Data Preprocessing", []),
            title="Data Preprocessing Insights"
        )
    )

    # ------------------------------------------------------
    # DATA VISUALIZATION
    # ------------------------------------------------------

    visualization_parts = []

    if visualizations:

        for name, figure in visualizations.items():

            title = str(name).replace("_", " ").title()

            try:

                figure.update_layout(
                    template="plotly_white",
                    paper_bgcolor="white",
                    plot_bgcolor="white"
                )

                chart_html = figure.to_html(
                    full_html=False,
                    include_plotlyjs=(
                        "cdn" if not visualization_parts else False
                    ),
                    config={
                        "responsive": True,
                        "displaylogo": False
                    }
                )

                chart_insights = visualization_insights.get(
                    name,
                    []
                )

                visualization_parts.append(
                    f"""
                    <div class="chart-container">
                        <h3>{escape(title)}</h3>
                        {chart_html}
                        {_insights_html(
                            chart_insights,
                            title="Visualization Insights"
                        )}
                    </div>
                    """
                )

            except Exception as error:

                visualization_parts.append(
                    f"""
                    <div class="chart-container">
                        <h3>{escape(title)}</h3>
                        <p class="warning-text">
                            Chart could not be rendered:
                            {escape(str(error))}
                        </p>
                    </div>
                    """
                )

    else:

        visualization_parts.append(
            "<p class='muted'>No visualizations supplied.</p>"
        )

    # No consolidated Data Visualization insights.
    # Every chart has its own individual insight section.

    visualization_section = "".join(visualization_parts)

    # ------------------------------------------------------
    # DASHBOARD
    # ------------------------------------------------------

    dashboard_parts = []

    if isinstance(dashboard_data, dict):

        # KPI results
        dashboard_parts.append(
            "<h3>Dashboard KPI Results</h3>"
        )

        dashboard_parts.append(
            _generic_html(
                dashboard_data.get("kpis", [])
            )
        )

        # Slicer results
        dashboard_parts.append(
            "<h3>Dashboard Slicer Results</h3>"
        )

        dashboard_parts.append(
            _generic_html(
                dashboard_rules.get("slicers", [])
                if isinstance(dashboard_rules, dict)
                else []
            )
        )

        # Individual dashboard charts
        for index, chart in enumerate(
            dashboard_data.get("charts", []),
            start=1
        ):

            rule = chart.get("chart_rule", {})
            chart_data = chart.get("chart_data")

            chart_title = rule.get(
                "title",
                f"Dashboard Chart {index}"
            )

            dashboard_parts.append(
                f"<h3>{escape(str(chart_title))}</h3>"
            )

            dashboard_parts.append(
                _generic_html(chart_data)
            )

    else:

        dashboard_parts.append(
            "<p class='muted'>Dashboard data is unavailable.</p>"
        )

    dashboard_parts.append(
        _insights_html(
            insights.get("Dashboard", []),
            title="Dashboard Insights"
        )
    )

    dashboard_section = "".join(dashboard_parts)

    # ------------------------------------------------------
    # OVERALL REPORT CONCLUSION
    # ------------------------------------------------------

    conclusion_section = _overall_conclusion_html(
        overall_conclusion
    )

    # ------------------------------------------------------
    # COMPLETE HTML REPORT
    # ------------------------------------------------------

    report_html = f"""<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>Data Analysis Report</title>

<style>

* {{
    box-sizing: border-box;
}}

body {{
    font-family: Arial, Helvetica, sans-serif;
    background: #f4f7fb;
    color: #263445;
    margin: 0;
    padding: 24px;
    line-height: 1.55;
}}

.report-container {{
    max-width: 1250px;
    margin: auto;
}}

.report-header {{
    background: #17365d;
    color: white;
    padding: 28px;
    border-radius: 10px;
    margin-bottom: 20px;
}}

.report-header h1 {{
    margin: 0;
    font-size: 28px;
}}

.report-header p {{
    color: #dce6f1;
    margin-bottom: 0;
}}

section {{
    background: white;
    padding: 22px;
    margin-bottom: 18px;
    border-radius: 9px;
    box-shadow: 0 2px 8px rgba(0,0,0,.04);
    overflow-x: auto;
}}

h2 {{
    color: #17365d;
    margin-top: 0;
    font-size: 21px;
}}

h3 {{
    color: #245b78;
    margin: 16px 0 8px;
    font-size: 16px;
}}

.table-wrap {{
    width: 100%;
    overflow-x: auto;
    margin: 10px 0;
}}

.data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}}

.data-table th {{
    background: #e8eef5;
    color: #17365d;
    font-weight: 700;
    text-align: left;
}}

.data-table th,
.data-table td {{
    border: 1px solid #dce3eb;
    padding: 9px 11px;
    text-align: left;
    vertical-align: top;
    overflow-wrap: anywhere;
}}

.data-table tr:nth-child(even) {{
    background: #f8fafc;
}}

.finding-list {{
    padding-left: 22px;
    margin-bottom: 0;
}}

.finding-list li {{
    margin-bottom: 9px;
}}

.muted {{
    color: #718096;
}}

.warning-text {{
    color: #a15c00;
}}

.analysis-item {{
    border-bottom: 1px solid #e7edf4;
    padding: 8px 0 14px;
}}

.gemini-warning {{
    background: #fff7ed;
    border-left: 4px solid #c2410c;
    color: #7c2d12;
    padding: 12px 16px;
    margin-top: 16px;
    border-radius: 6px;
}}

.gemini-warning ul {{
    margin-bottom: 0;
}}

.insights-box {{
    background: #f8fafc;
    border-left: 4px solid #2563eb;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 14px 0;
}}

.insights-box h3 {{
    margin-top: 0;
}}

.chart-container {{
    border: 1px solid #e3e9f0;
    border-radius: 8px;
    padding: 12px;
    margin: 16px 0;
    background: white;
    overflow-x: auto;
}}

.chart-container .js-plotly-plot {{
    width: 100%;
}}

.dashboard-image {{
    width: 100%;
    margin: 15px 0 25px;
    text-align: center;
}}

.dashboard-image img {{
    width: 100%;
    height: auto;
    border: 1px solid #dce3eb;
    border-radius: 8px;
}}

.full-data-details {{
    margin: 12px 0 18px;
    padding: 10px 12px;
    border: 1px solid #dce3eb;
    border-radius: 7px;
    background: #fbfcfe;
}}

.full-data-details summary {{
    cursor: pointer;
    color: #245b78;
    font-weight: 700;
}}

.conclusion-section {{
    background: #f8fafc;
    border-left: 5px solid #17365d;
    padding: 18px;
    border-radius: 7px;
}}

.report-footer {{
    text-align: center;
    color: #718096;
    padding: 18px;
    font-size: 12px;
}}

@media print {{

    body {{
        background: white;
        padding: 8px;
    }}

    section {{
        box-shadow: none;
        page-break-inside: avoid;
    }}

}}

</style>

</head>

<body>

<div class="report-container">

<header class="report-header">

    <h1>Data Analysis Report</h1>

    {gemini_error_html}

    <p>
        AI-powered data profiling, validation, cleaning,
        analysis, preprocessing, visualization and dashboard insights
    </p>

    <p>
        Generated:
        {pd.Timestamp.now().strftime("%d %B %Y, %I:%M %p")}
    </p>

</header>


<section>

    <h2>1. Executive Summary</h2>

    {executive_section}

</section>


<section>

    <h2>2. Dataset Overview</h2>

    {overview_section}

</section>


<section>

    <h2>3. Data Profiling</h2>

    {profiling_section}

</section>


<section>

    <h2>4. Data Validation</h2>

    {validation_section}

</section>


<section>

    <h2>5. Data Cleaning</h2>

    {cleaning_section}

</section>


<section>

    <h2>6. Data Analysis</h2>

    {analysis_section}

</section>


<section>

    <h2>7. Data Preprocessing</h2>

    {preprocessing_section}

</section>


<section>

    <h2>8. Data Visualization</h2>

    {visualization_section}

</section>


<section>

    <h2>9. Dashboard</h2>

    {dashboard_section}

</section>


<section>

    <h2>10. Overall Report Conclusion</h2>

    <div class="conclusion-section">

        {conclusion_section}

    </div>

</section>


<footer class="report-footer">

    Generated automatically by
    AI-Powered Multi-Agent Data Analyst

</footer>

</div>

</body>

</html>
"""

    # ------------------------------------------------------
    # SAVE REPORT
    # ------------------------------------------------------

    output.write_text(
        report_html,
        encoding="utf-8"
    )

    return output