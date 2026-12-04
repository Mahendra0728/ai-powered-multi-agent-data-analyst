
from utils.data_visualization import create_visualizations

from agents.visualization_rule_generator import VisualizationRuleGenerator


class DataVisualizationAgent:

    def __init__(self):
        self.rule_generator = VisualizationRuleGenerator()

    def run(self, df):

        if df is None:
            raise ValueError("No dataset provided.")

        if df.empty:
            raise ValueError("Cannot visualize an empty dataset.")

        # Generate visualization rules using Gemini
        visualization_rules = self.rule_generator.run(df)

        # Check generated rules
        if not visualization_rules:
            raise ValueError(
                "Gemini did not generate any visualization rules."
            )

        # Create visualizations using Python
        visualizations = create_visualizations(
            df,
            visualization_rules
        )

        return {
            "visualization_rules": visualization_rules,
            "visualizations": visualizations,
            "status": "success"
        }
