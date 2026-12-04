import json

from utils.gemini_utils import generate_response
from utils.json_utils import parse_json_response
from utils.determinism import dataframe_fingerprint


class PreprocessingRuleGenerator:

    def run(self, df):
        if df is None or df.empty:
            raise ValueError("Cannot generate preprocessing rules for an empty dataset.")

        columns_info = {}

        for column in df.columns:
            columns_info[column] = {
                "data_type": str(df[column].dtype),
                "sample_values": df[column].dropna().head(5).tolist(),
                "missing_values": int(df[column].isna().sum())
            }

        prompt = f"""
        You are an expert data preprocessing specialist.

        Examine this dataset information:
        {json.dumps(columns_info, default=str)}

        Identify useful date-based preprocessing transformations.

        Supported operations:
        1. extract_year
        2. extract_month
        3. extract_day

        Rules:
        - Use only existing dataset columns.
        - Use only columns that contain date information.
        - Do not invent column names.
        - Do not create unnecessary or duplicate columns.
        - Generate only useful transformations.
        - If no useful transformations are needed, return an empty JSON object {{}}.

        Return ONLY a JSON object in this format:
        {{
            "Order_Year": {{
                "source_column": "Order_Date",
                "operation": "extract_year"
            }},
            "Order_Month": {{
                "source_column": "Order_Date",
                "operation": "extract_month"
            }}
        }}
        """

        response = generate_response(prompt, cache_key=dataframe_fingerprint(df))
        preprocessing_rules = parse_json_response(
            response, dict, "preprocessing rules"
        )

        return preprocessing_rules
