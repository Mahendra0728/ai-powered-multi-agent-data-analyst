
from utils.data_analysis import (
    analyze_dataset,
    get_analysis_summary
)

from agents.analysis_rule_generator import AnalysisRuleGenerator


class DataAnalysisAgent:

    def __init__(self):
        self.rule_generator = AnalysisRuleGenerator()

    def run(self, df):

        if df is None:
            raise ValueError("No dataset provided.")

        if df.empty:
            raise ValueError("Cannot analyze an empty dataset.")

        # Generate analysis rules using Gemini
        analysis_rules = self.rule_generator.run(df)

        # Execute analysis rules
        analysis_results = analyze_dataset(
            df,
            analysis_rules
        )

        # Generate analysis summary
        analysis_summary = get_analysis_summary(
            analysis_results
        )

        return {
            "analysis_rules": analysis_rules,
            "analysis_results": analysis_results,
            "analysis_summary": analysis_summary,
            "status": "success"
        }

