"""Utilitaires partagés : arguments, noms de tables, session Spark."""
import argparse

TABLE_BRONZE = "consumption_bronze"
TABLE_SILVER = "consumption_silver"
TABLE_FEATURES = "consumption_features"
TABLE_PREDICTIONS = "consumption_predictions"
TABLE_MONITORING = "model_monitoring"
MODEL_NAME = "consumption_forecaster"


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    return parser


def full_name(catalog: str, schema: str, name: str) -> str:
    return f"{catalog}.{schema}.{name}"


def get_spark():
    # Import local : les tests unitaires n'ont pas besoin de Spark
    from pyspark.sql import SparkSession
    return SparkSession.builder.getOrCreate()


def ensure_schema(spark, catalog: str, schema: str) -> None:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")


def write_table(spark, pdf, table: str, mode: str = "overwrite") -> None:
    (spark.createDataFrame(pdf).write.mode(mode)
        .option("overwriteSchema", "true").saveAsTable(table))
    print(f"Table écrite : {table} ({len(pdf)} lignes, mode={mode})")


def read_table(spark, table: str):
    import pandas as pd
    pdf = spark.table(table).toPandas()
    if "timestamp" in pdf.columns:
        pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])
    return pdf
