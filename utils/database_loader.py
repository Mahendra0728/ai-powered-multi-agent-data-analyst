
import re
import pandas as pd

from sqlalchemy import create_engine, text, URL, inspect


# ==================================================
# 1. CREATE DATABASE ENGINE
# ==================================================

def create_database_engine(
    database_type,
    username=None,
    password=None,
    host=None,
    port=None,
    database=None
):

    # PostgreSQL
    if database_type == "PostgreSQL":

        url = URL.create(
            "postgresql+psycopg",
            username=username,
            password=password,
            host=host,
            port=int(port),
            database=database
        )

    # MySQL
    elif database_type == "MySQL":

        url = URL.create(
            "mysql+pymysql",
            username=username,
            password=password,
            host=host,
            port=int(port),
            database=database
        )

    # MariaDB
    elif database_type == "MariaDB":

        url = URL.create(
            "mariadb+mariadbconnector",
            username=username,
            password=password,
            host=host,
            port=int(port),
            database=database
        )

    # SQL Server
    elif database_type == "SQL Server":

        url = URL.create(
            "mssql+pyodbc",
            username=username,
            password=password,
            host=host,
            port=int(port),
            database=database,
            query={
                "driver": "ODBC Driver 18 for SQL Server",
                "TrustServerCertificate": "yes"
            }
        )

    # Oracle
    elif database_type == "Oracle":

        url = URL.create(
            "oracle+oracledb",
            username=username,
            password=password,
            host=host,
            port=int(port),
            query={
                "service_name": database
            }
        )

    # SQLite
    elif database_type == "SQLite":

        url = URL.create(
            "sqlite",
            database=database
        )

    else:

        raise ValueError(
            f"Unsupported database type: {database_type}"
        )

    engine = create_engine(
        url,
        pool_pre_ping=True
    )

    return engine


# ==================================================
# 2. VALIDATE SQL QUERY
# ==================================================

def validate_select_query(query):

    if not isinstance(query, str) or not query.strip():

        raise ValueError("SQL query cannot be empty.")

    cleaned_query = query.strip()

    if not re.match(
        r"^SELECT\b",
        cleaned_query,
        flags=re.IGNORECASE
    ):

        raise ValueError(
            "Only SELECT queries are allowed."
        )

    if ";" in cleaned_query:

        raise ValueError(
            "Multiple SQL statements are not allowed."
        )

    if (
        "--" in cleaned_query
        or "/*" in cleaned_query
        or "*/" in cleaned_query
    ):

        raise ValueError(
            "SQL comments are not allowed."
        )

    forbidden_keywords = [
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "MERGE",
        "GRANT",
        "REVOKE",
        "EXEC",
        "EXECUTE",
        "CALL",
        "INTO"
    ]

    for keyword in forbidden_keywords:

        pattern = rf"\b{keyword}\b"

        if re.search(
            pattern,
            cleaned_query,
            flags=re.IGNORECASE
        ):

            raise ValueError(
                f"SQL keyword '{keyword}' is not allowed."
            )

    return cleaned_query


# ==================================================
# 3. LOAD DATA FROM DATABASE
# ==================================================

def load_data_from_database(engine, query):

    safe_query = validate_select_query(query)

    with engine.connect() as connection:

        df = pd.read_sql(
            text(safe_query),
            connection
        )

    return df


# ==================================================
# 4. GET DATABASE TABLE NAMES
# ==================================================

def get_database_tables(engine):

    inspector = inspect(engine)

    tables = inspector.get_table_names()

    if not tables:

        raise ValueError(
            "No tables found in the selected database."
        )

    return tables


