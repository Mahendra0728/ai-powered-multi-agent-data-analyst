from utils.data_cleaning import (
    clean_dataset,
    get_cleaning_summary
)

from agents.cleaning_rule_generator import CleaningRuleGenerator


class DataCleaningAgent:

    def __init__(self):
        self.rule_generator = CleaningRuleGenerator()

    def run(self, df):

        if df is None:
            raise ValueError("No dataset provided.")

        if df.empty:
            raise ValueError("Cannot clean an empty dataset.")

        # Generate cleaning rules using Gemini
        cleaning_rules = self.rule_generator.run(df)

        # Execute cleaning rules
        cleaned_df = clean_dataset(
            df,
            cleaning_rules
        )

        # Generate cleaning summary
        cleaning_summary = get_cleaning_summary(
            df,
            cleaned_df
        )

        return {
            "cleaning_rules": cleaning_rules,
            "cleaned_df": cleaned_df,
            "cleaning_summary": cleaning_summary,
            "status": "success"
        }