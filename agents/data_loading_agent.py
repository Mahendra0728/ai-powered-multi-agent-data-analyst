
from utils.data_loading import load_file, get_file_info
from utils.database_loader import (
    create_database_engine,
    load_data_from_database
)


class DataLoadingAgent:

    def run(
        self,
        source_type,
        uploaded_file=None,
        database_config=None,
        sql_query=None
    ):

        # 1. Load CSV or Excel file
        if source_type == "file":

            if uploaded_file is None:
                raise ValueError("No file provided.")

            # Reset file pointer
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)

            # Load dataset
            df = load_file(uploaded_file)

            # Get file information
            file_info = get_file_info(uploaded_file)

        # 2. Load data from SQL database
        elif source_type == "database":

            if not database_config:
                raise ValueError("Database configuration is missing.")

            if not sql_query:
                raise ValueError("SQL query is missing.")

            # Create database connection
            engine = create_database_engine(
                **database_config
            )

            try:
                # Execute query and load DataFrame
                df = load_data_from_database(
                    engine,
                    sql_query
                )

            finally:
                engine.dispose()

            # Database information
            file_info = {
                "source": "Database",
                "database_type": database_config["database_type"],
                "database_name": database_config["database"],
                "rows": len(df),
                "columns": len(df.columns)
            }

        else:
            raise ValueError("Unsupported data source.")

        # 3. Check whether dataset is empty
        if df.empty:
            raise ValueError("The dataset is empty.")

        return {
            "df": df,
            "file_info": file_info,
            "status": "success"
        }

