
import json
import pandas as pd

from utils.gemini_utils import generate_response
from utils.json_utils import parse_json_response
from utils.determinism import dataframe_fingerprint
from utils.privacy_utils import (build_private_metadata, local_category_rules,
                                 restore_aliases, safe_cache_key)


class CleaningRuleGenerator:

    def run(self, df):

        if df is None or df.empty:
            raise ValueError(
                "Cannot generate cleaning rules for an empty dataset."
            )

        metadata, aliases = build_private_metadata(df)
        columns_info = {}

        # Maximum unique categories sent to Gemini per column
        MAX_CATEGORIES = 50

        for column in df.columns:

            column_data = df[column]

            columns_info[column] = {
                "data_type": str(column_data.dtype),
                "missing_values": int(column_data.isna().sum()),
                "unique_values_count": int(column_data.nunique())
            }

            # Identify categorical columns
            is_categorical = (
                pd.api.types.is_object_dtype(column_data)
                or pd.api.types.is_string_dtype(column_data)
                or isinstance(column_data.dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(column_data)
            )

            unique_count = column_data.nunique(dropna=True)

            # Category values remain local. This legacy local branch is never
            # included in the outbound metadata below.
            if (
                is_categorical
                and 1 < unique_count <= MAX_CATEGORIES
            ):

                columns_info[column]["category_mapping_allowed"] = False

            else:

                columns_info[column]["category_mapping_allowed"] = False


        # Discard raw values before constructing the outbound prompt.
        columns_info = metadata

        prompt = f"""
        You are an expert data cleaning specialist.

        Examine the following dataset information:

        {json.dumps(columns_info, default=str)}

        PRIVACY: C### aliases replace real column names. This metadata contains
        no records or category values. Do not request, infer, or emit values,
        names, job roles, category mappings, or direct replacements.

        Generate suitable data cleaning rules.

        SUPPORTED CLEANING OPERATIONS:

        1. remove_duplicates:
           - true or false
           - Top-level key

        2. remove_negative:
           - true or false

        3. numeric_range:
           - [minimum_value, maximum_value]

        4. fill_numeric:
           - true or false
           - Missing numeric values will be filled using median.

        5. fill_categorical:
           - true or false
           - Missing categorical values will be filled using mode.

        6. datetime:
           - true or false

        7. standardize_text:
           - true or false
           - case can be title, lower, upper, preserve.

        8. standardize_categories:
           - A dictionary mapping inconsistent category values
             to their canonical values.

        9. mapping:
           - A dictionary for direct value replacement.

        IMPORTANT CATEGORICAL STANDARDIZATION INSTRUCTIONS:

        - Examine the unique_values provided for each categorical column.
        - Identify values that represent the same category.
        - Identify capitalization inconsistencies.
        - Identify unnecessary spaces.
        - Identify obvious spelling variations.
        - Identify common abbreviations where the meaning is clear.
        - Generate standardize_categories mappings when necessary.
        - Use lowercase, trimmed mapping keys.
        - Mapping values must use consistent canonical category names.
        - Use only actual values found in the dataset.
        - Never invent new categories.
        - Never merge categories that have different meanings.
        - Do not merge categories just because their names look similar.
        - Do not map high-cardinality columns when
          category_mapping_allowed is false.
        - If all values are already consistent, do not generate
          unnecessary category mappings.

        EXAMPLES:

        Department:
        Existing values:
        ["HR", "Human Resources", "human resources",
         "Tech", "Technology", "technology", "finance"]

        Suitable mapping:
        {{
            "hr": "Human Resources",
            "human resources": "Human Resources",
            "tech": "Technology",
            "technology": "Technology",
            "finance": "Finance"
        }}

        Education:
        Existing values:
        ["Bachelor'S", "Bachelors", "Master's", "Diploma"]

        Suitable mapping:
        {{
            "bachelor's": "Bachelor's",
            "bachelors": "Bachelor's"
        }}

        IMPORTANT:
        - Do not merge Bachelor's and Master's.
        - Do not merge unrelated departments.
        - Preserve meaningful distinctions.

        OTHER CLEANING RULES:

        - Use only existing dataset columns.
        - Only use supported cleaning operations.
        - Do not invent columns.
        - Do not apply unnecessary cleaning.
        - Do not remove negative values unless they are invalid
          for that particular column.
        - Do not invent numeric ranges.
        - Use domain-justified numeric ranges only.
        - Do not fill missing values unless a suitable strategy
          is clear.
        - Do not convert a column to datetime unless it contains
          date information.
        - Return an empty object {{}} if no cleaning is required.

        REQUIRED JSON STRUCTURE:

        {{
            "remove_duplicates": true,

            "Age": {{
                "remove_negative": true,
                "numeric_range": [18, 100],
                "fill_numeric": true
            }},

            "Gender": {{
                "fill_categorical": true,
                "standardize_text": true,
                "case": "title"
            }},

            "Department": {{
                "standardize_categories": {{
                    "hr": "Human Resources",
                    "human resources": "Human Resources",
                    "tech": "Technology",
                    "technology": "Technology"
                }}
            }}
        }}

        Return ONLY a valid JSON object.
        Do not include explanations or Markdown code fences.
        """

        response = generate_response(prompt, cache_key=safe_cache_key(metadata, "cleaning"))

        cleaning_rules = parse_json_response(
            response,
            dict,
            "cleaning rules"
        )

        cleaning_rules = restore_aliases(cleaning_rules, aliases)
        # AI may not create value-level rules. Apply only deterministic local
        # whitespace/case normalization discovered from the in-memory data.
        for rules in cleaning_rules.values():
            if isinstance(rules, dict):
                rules.pop("standardize_categories", None)
                rules.pop("mapping", None)
        for column, rules in local_category_rules(df).items():
            cleaning_rules.setdefault(column, {}).update(rules)
        return cleaning_rules
