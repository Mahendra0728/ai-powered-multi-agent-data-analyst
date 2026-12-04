
import pandas as pd

from agents.data_loading_agent import DataLoadingAgent
from agents.data_profiling_agent import DataProfilingAgent
from agents.data_validation_agent import DataValidationAgent
from agents.data_cleaning_agent import DataCleaningAgent
from agents.data_analysis_agent import DataAnalysisAgent
from agents.preprocessing_rule_generator import PreprocessingRuleGenerator
from agents.data_visualization_agent import DataVisualizationAgent
from agents.reporting_agent import ReportingAgent

from workflow.state import DataAnalystState


# Initialize Agents
loading_agent = DataLoadingAgent()
profiling_agent = DataProfilingAgent()
validation_agent = DataValidationAgent()
cleaning_agent = DataCleaningAgent()
analysis_agent = DataAnalysisAgent()
preprocessing_rule_generator = PreprocessingRuleGenerator()
visualization_agent = DataVisualizationAgent()
reporting_agent = ReportingAgent()


# 1. Loading
def load_data_node(state: DataAnalystState):

    result = loading_agent.run(
        source_type=state.get("source_type", "file"),
        uploaded_file=state.get("uploaded_file"),
        database_config=state.get("database_config"),
        sql_query=state.get("sql_query")
    )

    return {
        "df": result["df"],
        "file_info": result["file_info"],
        "loading_status": result["status"]
    }



# 2. Profiling
def profile_data_node(state: DataAnalystState):

    result = profiling_agent.run(state["df"])

    return {
        "profile_results": result["profile_results"],
        "profiling_status": result["status"]
    }


# 3. Validation
def validate_data_node(state: DataAnalystState):

    result = validation_agent.run(state["df"])

    return {
        "validation_rules": result["validation_rules"],
        "validation_results": result["validation_results"],
        "validation_summary": result["validation_summary"],
        "validation_status": result["status"]
    }


# 4. Cleaning
def clean_data_node(state: DataAnalystState):

    result = cleaning_agent.run(state["df"])

    return {
        "cleaning_rules": result["cleaning_rules"],
        "cleaned_df": result["cleaned_df"],
        "cleaning_summary": result["cleaning_summary"],
        "cleaning_status": result["status"]
    }



# 5. Analysis
def analyze_data_node(state: DataAnalystState):

    # Use the cleaned dataset for analysis
    result = analysis_agent.run(state["cleaned_df"])

    return {
        "analysis_rules": result["analysis_rules"],
        "analysis_results": result["analysis_results"],
        "analysis_summary": result["analysis_summary"],
        "analysis_status": result["status"]
    }



# 6. Preprocessing
def preprocess_data_node(state: DataAnalystState):

    # Get the cleaned dataset
    df = state["cleaned_df"].copy()

    # Generate preprocessing rules using Gemini
    preprocessing_rules = preprocessing_rule_generator.run(df)

    # Execute preprocessing rules
    for new_column, rule in preprocessing_rules.items():

        source_column = rule["source_column"]
        operation = rule["operation"]

        # Check whether source column exists
        if source_column not in df.columns:
            raise ValueError(
                f"Source column '{source_column}' not found."
            )

        # Convert source column into datetime
        dates = pd.to_datetime(
            df[source_column],
            errors="coerce"
        )

        # Extract year
        if operation == "extract_year":
            df[new_column] = dates.dt.year

        # Extract month
        elif operation == "extract_month":
            df[new_column] = dates.dt.month

        # Extract day
        elif operation == "extract_day":
            df[new_column] = dates.dt.day

        else:
            raise ValueError(
                f"Unsupported preprocessing operation: {operation}"
            )

    return {
        "cleaned_df": df,
        "preprocessing_rules": preprocessing_rules
    }


# 7. Visualization
def visualize_data_node(state: DataAnalystState):

    result = visualization_agent.run(state["cleaned_df"])

    return {
        "visualization_rules": result["visualization_rules"],
        "visualizations": result["visualizations"],
        "visualization_status": result["status"]
    }


# 8. Reporting
def generate_report_node(state: DataAnalystState):

    result = reporting_agent.run(
        df=state["df"],
        cleaned_df=state["cleaned_df"],
        profile_results=state["profile_results"],
        analysis_summary=state["analysis_summary"],
        analysis_results=state["analysis_results"],
        validation_summary=state["validation_summary"],
        cleaning_summary=state["cleaning_summary"],
        visualizations=state["visualizations"],
        output_path=state.get("output_path")
        or "reports/data_analysis_report.html"
    )

    return {
        "report_path": result["report_path"],
        "reporting_status": result["status"]
    }

