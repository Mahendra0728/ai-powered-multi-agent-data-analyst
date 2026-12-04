from utils.reporting import generate_html_report


class ReportingAgent:

    def run(
        self,
        df,
        cleaned_df,
        profile_results,
        analysis_summary,
        analysis_results,
        validation_summary,
        cleaning_summary,
        visualizations,
        preprocessing_rules=None,
        dashboard_rules=None,
        dashboard_data=None,
        output_path="reports/data_analysis_report.html"
    ):

        # --------------------------------------------------
        # VALIDATE INPUT DATA
        # --------------------------------------------------

        if df is None:
            raise ValueError("Original dataset not provided.")

        if cleaned_df is None:
            raise ValueError("Cleaned dataset not provided.")

        if df.empty or cleaned_df.empty:
            raise ValueError(
                "Cannot generate a report from an empty dataset."
            )

        # --------------------------------------------------
        # GENERATE HTML REPORT
        # --------------------------------------------------

        report_path = generate_html_report(
            df=df,
            cleaned_df=cleaned_df,
            profile_results=profile_results,
            analysis_summary=analysis_summary,
            analysis_results=analysis_results,
            validation_summary=validation_summary,
            cleaning_summary=cleaning_summary,
            preprocessing_rules=preprocessing_rules,
            visualizations=visualizations,
            dashboard_rules=dashboard_rules,
            dashboard_data=dashboard_data,
            output_path=output_path
        )

        return {
            "report_path": report_path,
            "status": "success"
        }
