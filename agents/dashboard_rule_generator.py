
import json
import pandas as pd

from utils.gemini_utils import generate_response
from utils.determinism import dataframe_fingerprint


class DashboardRuleGenerator:

    def _convert_analysis_results(self, analysis_results):

        converted_results = {}

        if not isinstance(analysis_results, dict):
            return str(analysis_results)

        for name, result in analysis_results.items():

            if isinstance(result, pd.DataFrame):
                converted_results[name] = {
                    "type": "DataFrame",
                    "shape": result.shape,
                    "data": result.head(10).to_dict(
                        orient="records"
                    )
                }

            elif isinstance(result, pd.Series):
                converted_results[name] = {
                    "type": "Series",
                    "data": result.head(10).to_dict()
                }

            else:
                converted_results[name] = str(result)

        return converted_results

    def run(
        self,
        df,
        analysis_results=None,
        analysis_summary=None
    ):

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        columns_info = []

        for column in df.columns:

            columns_info.append({
                "column": column,
                "dtype": str(df[column].dtype),
                "sample_values": (
                    df[column]
                    .dropna()
                    .astype(str)
                    .head(5)
                    .tolist()
                ),
                "unique_values": int(df[column].nunique()),
                "missing_values": int(df[column].isna().sum())
            })

        converted_results = self._convert_analysis_results(
            analysis_results
        )

        if isinstance(analysis_summary, pd.DataFrame):
            converted_summary = (
                analysis_summary
                .head(30)
                .to_dict(orient="records")
            )
        elif isinstance(analysis_summary, pd.Series):
            converted_summary = analysis_summary.to_dict()
        else:
            converted_summary = analysis_summary

        prompt = f"""
You are an expert data analyst and dashboard designer.

Generate a professional dashboard configuration based
on the actual dataset and Data Analysis Agent findings.

DATASET INFORMATION:
{json.dumps(columns_info, default=str, indent=2)}

DATA ANALYSIS RESULTS:
{json.dumps(converted_results, default=str, indent=2)}

DATA ANALYSIS SUMMARY:
{json.dumps(converted_summary, default=str, indent=2)}

REQUIREMENTS:

1. Generate exactly 3 KPIs.
2. Generate exactly 2 slicers.
3. Generate exactly 4 charts.
4. Use only actual dataset columns.
5. Do not invent metrics or columns.
6. Choose meaningful business insights.
7. KPI aggregation must be:
   sum, mean, count, nunique, min, max.
8. Slicer types must be:
   categorical, numeric, date.
9. Chart types must be selected from:
   bar, line, pie, histogram, scatter,
   box, area, violin, heatmap.
10. Use meaningful chart titles and axis titles.
11. Use valid hexadecimal colors.
12. Histogram requires a numeric column.
13. Scatter requires two numeric columns.
14. Box and violin require a numeric Y column.
15. Heatmap requires at least two numeric columns.

IDENTIFIER COLUMN RULE:

Columns such as Employee_ID, Customer_ID, Ticket_ID,
Order_ID and similar unique identifiers are IDs.

Do not use an ID column as a numerical business measure.

When the purpose of a chart is to count records by category
or year, set y_column to null and aggregation to "count".

HIRING TREND RULE:

For an HR hiring trend:
- Use Hire Year or Hire Date as X.
- Count employee records.
- Do not sum or average Employee_ID.
- Use "Number of Hires" as the Y-axis title.

DATE TREND RULE:

For date-based trends, aggregate records by year
where the analysis is yearly.

HOVER LABEL RULE:

Generate meaningful business labels using the dataset.

Examples:
HR:
"Hire Year", "Number of Hires"

Retail:
"Product Category", "Total Sales"

IT Service Desk:
"Ticket Priority", "Number of Tickets"

Do not use raw ID columns as chart metrics.

DASHBOARD TITLE:

Generate a descriptive title based on the actual dataset
and business objective.

Examples:
HR Analytics & Workforce Attrition Dashboard
Retail Sales & Profit Performance Dashboard
IT Service Desk Performance & Resolution Dashboard

Do not blindly copy these examples.

RETURN ONLY VALID JSON.

Required structure:

{{
    "dashboard_title": "Dataset-specific Dashboard Title",

    "kpis": [
        {{
            "title": "KPI Title",
            "column": "column_name",
            "aggregation": "count",
            "description": "KPI description",
            "color": "#2563EB"
        }}
    ],

    "slicers": [
        {{
            "column": "column_name",
            "type": "categorical",
            "label": "Slicer Label"
        }}
    ],

    "charts": [
        {{
            "chart_type": "line",
            "title": "Chart Title",
            "x_column": "Hire_Year",
            "y_column": null,
            "aggregation": "count",
            "color": "#16A34A",
            "x_axis_title": "Hire Year",
            "y_axis_title": "Number of Hires"
        }}
    ],

    "colors": {{
        "primary": "#2563EB",
        "secondary": "#16A34A",
        "tertiary": "#F59E0B",
        "quaternary": "#9333EA"
    }}
}}
"""

        response = generate_response(prompt, cache_key=dataframe_fingerprint(df))

        if not response:
            raise ValueError("Gemini returned an empty response.")

        response = response.strip()

        if response.startswith("```"):
            response = response.split("\n", 1)[1]
            response = response.rsplit("```", 1)[0].strip()

        try:
            rules = json.loads(response)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid Gemini JSON: {e}")

        required_sections = [
            "dashboard_title",
            "kpis",
            "slicers",
            "charts",
            "colors"
        ]

        for section in required_sections:
            if section not in rules:
                raise ValueError(f"Missing section: {section}")

        if not isinstance(rules["dashboard_title"], str):
            raise ValueError("Invalid dashboard title.")

        if not rules["dashboard_title"].strip():
            raise ValueError("Dashboard title is empty.")

        if len(rules["kpis"]) != 3:
            raise ValueError("Exactly 3 KPIs are required.")

        if len(rules["slicers"]) != 2:
            raise ValueError("Exactly 2 slicers are required.")

        if len(rules["charts"]) != 4:
            raise ValueError("Exactly 4 charts are required.")

        supported_types = [
            "bar", "line", "pie", "histogram", "scatter",
            "box", "area", "violin", "heatmap"
        ]

        for kpi in rules["kpis"]:
            if kpi.get("column") not in df.columns:
                raise ValueError(
                    f"Invalid KPI column: {kpi.get('column')}"
                )

        for slicer in rules["slicers"]:
            if slicer.get("column") not in df.columns:
                raise ValueError(
                    f"Invalid slicer column: {slicer.get('column')}"
                )

        for chart in rules["charts"]:

            if chart.get("chart_type") not in supported_types:
                raise ValueError(
                    f"Unsupported chart type: {chart.get('chart_type')}"
                )

            for key in ["x_column", "y_column"]:

                column = chart.get(key)

                if column and column not in df.columns:
                    raise ValueError(
                        f"Invalid chart column: {column}"
                    )

        return rules
