
from agents.dashboard_rule_generator import DashboardRuleGenerator
from utils.dashboard import prepare_dashboard_data


class DashboardAgent:

    def __init__(self):
        self.rule_generator = DashboardRuleGenerator()

    def generate_rules(
        self,
        df,
        analysis_results=None,
        analysis_summary=None
    ):

        if df is None:
            raise ValueError("Dataset is not provided.")

        if df.empty:
            raise ValueError("Dataset is empty.")

        return self.rule_generator.run(
            df=df,
            analysis_results=analysis_results,
            analysis_summary=analysis_summary
        )

    def run(
        self,
        df,
        dashboard_rules,
        filters=None,
        chart_filters=None
    ):

        if df is None:
            raise ValueError("Dataset is not provided.")

        if df.empty:
            raise ValueError("Dataset is empty.")

        if not dashboard_rules:
            raise ValueError("Dashboard rules are not provided.")

        dashboard_data = prepare_dashboard_data(
            df=df,
            dashboard_rules=dashboard_rules,
            filters=filters,
            chart_filters=chart_filters
        )

        return {
            "dashboard_rules": dashboard_rules,
            "dashboard_data": dashboard_data,
            "status": "success"
        }
