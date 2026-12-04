import os
import pandas as pd


def load_csv(file_obj):
    return pd.read_csv(file_obj)


def load_excel(file_obj):
    return pd.read_excel(file_obj)


def load_file(file_obj):

    extension = os.path.splitext(
        getattr(file_obj, "name", str(file_obj))
    )[1].lower()

    if extension == ".csv":
        return load_csv(file_obj)

    elif extension == ".xlsx":
        return load_excel(file_obj)

    else:
        raise ValueError(
            "Unsupported file format. Use CSV or XLSX."
        )


def get_file_info(file_obj):

    file_name = getattr(
        file_obj,
        "name",
        os.path.basename(str(file_obj))
    )

    extension = os.path.splitext(file_name)[1].lower()

    if hasattr(file_obj, "getbuffer"):
        file_size = len(file_obj.getbuffer())
    else:
        file_size = os.path.getsize(file_obj)

    return {
        "file_name": os.path.basename(file_name),
        "file_extension": extension,
        "file_size_kb": round(file_size / 1024, 2)
    }
