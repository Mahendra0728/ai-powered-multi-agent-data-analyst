
import json

from utils.gemini_utils import generate_response
from utils.json_utils import parse_json_response
from utils.determinism import dataframe_fingerprint


class VisualizationRuleGenerator:

    def run(self, df):

        if df is None or df.empty:
            raise ValueError(
                "Cannot generate visualization rules for an empty dataset."
            )

        columns_info = {}

        for column in df.columns:

            columns_info[column] = {
                "data_type": str(df[column].dtype),
                "sample_values": df[column].dropna().head(5).tolist(),
                "unique_values": int(df[column].nunique())
            }

        prompt = f"""
        You are an expert data visualization specialist.

        Examine this dataset information:

        {json.dumps(columns_info, default=str)}

        Your task is to generate as many meaningful visualizations
        as possible, ideally 9 different charts when the dataset
        supports them.

        Do not limit your response to 3 to 6 charts.

        ONLY use these supported chart types:

        1. histogram: column
        2. bar: x_column, y_column, agg_func
        3. line: x_column, y_column, agg_func
        4. pie: names_column
        5. scatter: x_column, y_column
        6. box: x_column, y_column
        7. heatmap: no additional columns; uses all numerical columns
        8. violin: x_column, y_column
        9. area: x_column, y_column, agg_func
        10. yearly_hiring: date_column

        Rules:

        - Generate every suitable chart type that provides useful insights.
        - Aim for 9 charts if the dataset supports them.
        - Do not generate charts that are unsuitable for the dataset.
        - Use only existing dataset columns.
        - Use numeric columns for numerical axes.
        - Use categorical columns for category-based charts.
        - Use suitable date columns for line or area charts.
        - Use histogram for numerical distributions.
        - Use pie charts only for categorical columns with a reasonable
          number of unique values.
        - Use heatmap only when at least two numerical columns exist.
        - Use yearly_hiring only when the dataset contains hiring-related
          date information.
        - Do not invent column names.
        - Do not generate duplicate or unnecessary charts.
        - Avoid generating multiple charts that communicate exactly
          the same information.
        - Choose charts that provide different and useful insights.
        - Supported agg_func values: mean, sum, count, max, min.
        - Return an empty JSON object {{}} if no meaningful charts
          can be created.

        Return ONLY a valid JSON object.

        Use chart titles as keys and chart rule dictionaries as values.

        Example:

        {{
            "Salary Distribution": {{
                "chart_type": "histogram",
                "column": "Salary"
            }},
            "Average Salary by Department": {{
                "chart_type": "bar",
                "x_column": "Department",
                "y_column": "Salary",
                "agg_func": "mean"
            }},
            "Salary Correlation": {{
                "chart_type": "scatter",
                "x_column": "Age",
                "y_column": "Salary"
            }},
            "Salary by Department Boxplot": {{
                "chart_type": "box",
                "x_column": "Department",
                "y_column": "Salary"
            }},
            "Salary by Department Violin": {{
                "chart_type": "violin",
                "x_column": "Department",
                "y_column": "Salary"
            }}
        }}
        """

        response = generate_response(prompt, cache_key=dataframe_fingerprint(df))

        print(
            "Visualization Gemini Raw Response:",
            repr(response)
        )

        visualization_rules = parse_json_response(
            response,
            dict,
            "visualization rules"
        )

        return visualization_rules
