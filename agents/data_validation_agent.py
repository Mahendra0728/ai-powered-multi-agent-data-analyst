from utils.data_validation import (
    validate_dataset,
    get_validation_summary
)

from agents.validation_rule_generator import ValidationRuleGenerator


class DataValidationAgent:

    def __init__(self):
        self.rule_generator = ValidationRuleGenerator()

    def run(self, df):

        if df is None:
            raise ValueError("No dataset provided.")

        if df.empty:
            raise ValueError("Cannot validate an empty dataset.")

        # Generate validation rules automatically
        validation_rules = self.rule_generator.run(df)

        # Execute validation rules
        validation_results = validate_dataset(
            df,
            validation_rules
        )

        # Generate validation summary
        validation_summary = get_validation_summary(
            validation_results
        )

        return {
            "validation_rules": validation_rules,
            "validation_results": validation_results,
            "validation_summary": validation_summary,
            "status": "success"
        }