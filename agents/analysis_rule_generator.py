import json

from utils.gemini_utils import generate_response
from utils.json_utils import parse_json_response
from utils.determinism import dataframe_fingerprint
from utils.privacy_utils import build_private_metadata, restore_aliases, safe_cache_key


class AnalysisRuleGenerator:

    def run(self, df):
        if df is None or df.empty:
            raise ValueError("Cannot generate analysis rules for an empty dataset.")

        metadata, aliases = build_private_metadata(df)

        prompt = f"""
        You are an expert data analyst.

        Examine this dataset information:
        {json.dumps(metadata, default=str)}

        Privacy rules: aliases (C###) replace real column names. Do not ask
        for records, sample values, names, roles, or category values.

        Generate 3 to 6 useful data analysis rules.

        ONLY use these supported operations:

        1. aggregate: category_column, numeric_column, agg_func
        2. sort: column, ascending
        3. filter: column, condition, value
           Conditions: greater, less, equal, greater_equal,
           less_equal, not_equal
        4. percentage: column
        5. count: column
        6. top_n: column, n, ascending
        7. cumulative_sum: column
        8. percentage_of_total: column
        9. correlation: column1, column2
        10. crosstab: column1, column2
        11. pivot: index, columns, values, agg_func
        12. count_by_year: date_column

        Rules:
        - Use only existing dataset columns.
        - Use numeric columns for numerical operations.
        - Use categorical columns for category-based operations.
        - Use date columns for count_by_year.
        - Do not invent columns or values.
        - Do not use unsupported operations.
        - Do not generate unnecessary or duplicate analyses.
        - Use only these aggregation functions: mean, sum, count, min, max, median.
        - For top_n, use a reasonable value such as 5.
        - For ascending, use true or false.

        Return ONLY a JSON object. Use analysis names as keys and rule
        dictionaries as values. If no useful rules can be generated,
        return {{}}.

        Example:
        {{
            "Average Salary by Department": {{
                "operation": "aggregate",
                "category_column": "Department",
                "numeric_column": "Salary",
                "agg_func": "mean"
            }},
            "Top 5 Salaries": {{
                "operation": "top_n",
                "column": "Salary",
                "n": 5,
                "ascending": false
            }}
        }}
        """

        response = generate_response(prompt, cache_key=safe_cache_key(metadata, "analysis"))
        analysis_rules = parse_json_response(
            response, dict, "analysis rules"
        )

        return restore_aliases(analysis_rules, aliases)
