
from utils.data_profiling import profile_dataset


class DataProfilingAgent:

    def run(self, df):

        # Check whether dataset is provided
        if df is None:
            raise ValueError("No dataset provided.")

        # Check whether dataset is empty
        if df.empty:
            raise ValueError("Cannot profile an empty dataset.")

        # Perform data profiling
        profile_results = profile_dataset(df)

        return {
            "profile_results": profile_results,
            "status": "success"
        }

