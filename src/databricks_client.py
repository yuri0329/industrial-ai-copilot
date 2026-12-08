
import os
import re
import pandas as pd

from databricks import sql


def connect():

    return sql.connect(
        server_hostname=os.environ[
            "DATABRICKS_SERVER_HOSTNAME"
        ],
        http_path=os.environ[
            "DATABRICKS_HTTP_PATH"
        ],
        access_token=os.environ[
            "DATABRICKS_TOKEN"
        ]
    )


def query_table(query):

    with connect() as connection:
        with connection.cursor() as cursor:

            cursor.execute(query)

            columns = [
                col[0] for col in cursor.description
            ]

            return pd.DataFrame(
                cursor.fetchall(),
                columns=columns
            )


def get_prefix():

    prefix = os.environ["DATABRICKS_TABLE_PREFIX"]

    if not re.fullmatch(
        r"[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+",
        prefix
    ):
        raise ValueError("Invalid catalog/schema")

    return ".".join(
        f"`{part}`" for part in prefix.split(".")
    )


def get_pipeline_summary():

    prefix = get_prefix()

    return query_table(f"""
        SELECT 'Bronze' AS layer, COUNT(*) AS rows
        FROM {prefix}.ai4i_raw

        UNION ALL

        SELECT 'Silver', COUNT(*)
        FROM {prefix}.ai4i_cleaned

        UNION ALL

        SELECT 'Gold', COUNT(*)
        FROM {prefix}.ai4i_features

        UNION ALL

        SELECT 'Inference', COUNT(*)
        FROM {prefix}.ai4i_predictions
    """)


def get_predictions():

    prefix = get_prefix()

    return query_table(f"""
        SELECT *
        FROM {prefix}.ai4i_predictions
        ORDER BY predicted_risk DESC
        LIMIT 100
    """)


if __name__ == "__main__":

    print("[Connection Test]")
    print(query_table("SELECT 1 AS connected"))

    print("\n[Data Pipeline]")
    print(get_pipeline_summary())

    print("\n[Predictions]")
    print(get_predictions().head())
