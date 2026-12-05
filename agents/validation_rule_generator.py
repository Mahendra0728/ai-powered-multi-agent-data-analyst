
import json

from utils.gemini_utils import generate_response
from utils.json_utils import parse_json_response
from utils.determinism import dataframe_fingerprint
from utils.privacy_utils import build_private_metadata, restore_aliases, safe_cache_key


class ValidationRuleGenerator:

    def run(self, df):

        if df is None or df.empty:
            raise ValueError("Cannot generate validation rules for an empty dataset.")

        metadata, aliases = build_private_metadata(df)

        prompt = f"""
        You are an expert data validation specialist.

        Examine this dataset information:

        {json.dumps(metadata, default=str)}

        Privacy: use aliases only. Never request records, names, role values,
        category values, or allowed_values. Do not create categorical rules.

        Generate useful data validation rules.

        ONLY use these supported validation types:

        1. numeric:
           column, min, max

        2. categorical:
           column, allowed_values

        3. data_type:
           column, expected_type

        4. unique:
           column

        5. date_order:
           start_column, end_column

        Rules:

        - Use only existing dataset columns.
        - Do not invent column names.
        - Use numeric validation for numerical columns.
        - Use categorical validation for columns with limited categories.
        - Use data_type validation when checking expected data types.
        - Use unique validation only when a column should be unique.
        - Use date_order only when two related date columns exist.
        - For expected_type, use only: numeric, date, text.
        - Do not generate unnecessary rules.
        - Do not assume every column must be unique.
        - Use descriptive validation names as dictionary keys.
        - Return an empty JSON object if no useful rules can be generated.

        IMPORTANT:
        Return ONLY a JSON OBJECT (dictionary), NOT a list.
        Do not use an outer "rules" key.

        Example:

        {{
            "Employee ID Uniqueness": {{
                "type": "unique",
                "column": "Employee_ID"
            }},
            "Age Range": {{
                "type": "numeric",
                "column": "Age",
                "min": 18,
                "max": 100
            }},
            "Gender Categories": {{
                "type": "categorical",
                "column": "Gender",
                "allowed_values": ["Male", "Female"]
            }},
            "Hire Date Type": {{
                "type": "data_type",
                "column": "Hire_Date",
                "expected_type": "date"
            }},
            "Employment Date Order": {{
                "type": "date_order",
                "start_column": "Hire_Date",
                "end_column": "Exit_Date"
            }}
        }}
        """

        # Generate rules using Gemini
        response = generate_response(prompt, cache_key=safe_cache_key(metadata, "validation"))

        # Parse Gemini response into a Python dictionary
        validation_rules = restore_aliases(parse_json_response(
            response,
            dict,
            "validation rules"
        ), aliases)

        # Check supported validation types
        required_fields = {
            "numeric": {"type", "column"},
            "categorical": {"type", "column", "allowed_values"},
            "data_type": {"type", "column", "expected_type"},
            "unique": {"type", "column"},
            "date_order": {"type", "start_column", "end_column"}
        }

        for rule_name, rule in validation_rules.items():

            if not isinstance(rule, dict):
                raise ValueError(
                    f"Validation rule '{rule_name}' must be a dictionary."
                )

            rule_type = rule.get("type")

            if rule_type == "categorical":
                raise ValueError("Categorical value validation is local-only and not AI generated.")

            if rule_type not in required_fields:
                raise ValueError(
                    f"Unsupported validation type: {rule_type}"
                )

            missing_fields = required_fields[rule_type] - set(rule.keys())

            if missing_fields:
                raise ValueError(
                    f"Validation rule '{rule_name}' is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            # Check whether referenced columns exist
            if rule_type == "date_order":
                referenced_columns = [
                    rule["start_column"],
                    rule["end_column"]
                ]
            else:
                referenced_columns = [rule["column"]]

            for column in referenced_columns:
                if column not in df.columns:
                    raise ValueError(
                        f"Column '{column}' does not exist in the dataset."
                    )

        return validation_rules
