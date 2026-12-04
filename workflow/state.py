
from typing import TypedDict, Any


class DataAnalystState(TypedDict, total=False):

    # Input
    uploaded_file: Any
    source_type: str
    database_config: dict
    sql_query: str
    output_path: str

    # Data Loading Agent
    df: Any
    file_info: dict
    loading_status: str

    # Data Profiling Agent
    profile_results: Any
    profiling_status: str

    # Data Validation Agent
    validation_rules: dict
    validation_results: Any
    validation_summary: Any
    validation_status: str

    # Data Cleaning Agent
    cleaning_rules: dict
    cleaned_df: Any
    cleaning_summary: Any
    cleaning_status: str

    # Data Analysis Agent
    analysis_rules: dict
    analysis_results: Any
    analysis_summary: Any
    analysis_status: str

    # Data Preprocessing
    preprocessing_rules: dict

    # Data Visualization Agent
    visualization_rules: dict
    visualizations: Any
    visualization_status: str

    # Reporting Agent
    report_path: str
    reporting_status: str

