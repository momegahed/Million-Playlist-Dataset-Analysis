"""
JSON to Parquet converter for Million Playlist Dataset
Task 1: Big Dataset Handling - Efficient storage and query optimization
"""

import os
import sys
from typing import Optional
from pyspark.sql import SparkSession

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import config


def create_spark_session(app_name: str = "MPD_JSON_to_Parquet") -> SparkSession:
    """
    Create optimized Spark session for large JSON ingestion.

    Args:
        app_name: Name for the Spark application

    Returns:
        SparkSession
    """
    builder = SparkSession.builder.appName(app_name)

    # Apply configuration from config.py
    for key, value in config.SPARK_CONFIG.items():
        builder = builder.config(key, value)

    # Additional configs for JSON to Parquet conversion
    builder = builder.config("spark.sql.files.maxRecordsPerFile", "20000")

    return builder.getOrCreate()


def convert_json_to_parquet(
    input_path: Optional[str] = None,
    output_path: Optional[str] = None,
    show_preview: bool = True,
) -> bool:
    """
    Convert Million Playlist Dataset from JSON to Parquet format.

    This conversion provides:
    - 4-5x storage compression
    - 10x+ faster query performance
    - Columnar storage for efficient analytics

    Args:
        input_path: Path to JSON files (default: config.JSON_DATA_PATH)
        output_path: Path to save Parquet files (default: config.PARQUET_DATA_PATH)
        show_preview: Whether to show schema and sample count

    Returns:
        bool: True if successful, False otherwise
    """
    print("=" * 70)
    print("JSON TO PARQUET CONVERSION")
    print("=" * 70)
    print()

    # Use config paths if not specified
    input_path = input_path or config.JSON_DATA_PATH
    output_path = output_path or config.PARQUET_DATA_PATH

    # Validate input path
    input_dir = os.path.dirname(input_path)
    if not os.path.exists(input_dir):
        print(f"ERROR: Input directory not found: {input_dir}")
        print()
        print("Please run the downloader first:")
        print("  python src/data/downloader.py")
        print()
        return False

    # Check if JSON files exist
    json_files = [f for f in os.listdir(input_dir) if f.endswith(".json")]
    if not json_files:
        print(f"ERROR: No JSON files found in: {input_dir}")
        print()
        return False

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Found {len(json_files)} JSON files")
    print()

    # Create Spark session
    print("Creating Spark session...")
    spark = create_spark_session()
    print("✓ Spark session created")
    print()

    try:
        # Read JSON files
        print("Reading JSON files...")
        print("(This may take 2-3 minutes for full dataset)")
        print()

        df = (
            spark.read.option("multiLine", True)
            .option("mode", "PERMISSIVE")
            .json(input_path)
        )

        print("✓ JSON files loaded")
        print()

        # Show schema if requested
        if show_preview:
            print("Dataset Schema:")
            print("-" * 70)
            df.printSchema()
            print()

            # Count records
            print("Counting records...")
            record_count = df.count()
            print(f"✓ Total records: {record_count:,}")
            print()

        # Write to Parquet
        print("Converting to Parquet format...")
        print("(This may take 2-3 minutes)")
        print()

        df.write.mode("overwrite").parquet(output_path)

        print("=" * 70)
        print("CONVERSION COMPLETE")
        print("=" * 70)
        print(f"Parquet data saved to: {output_path}")
        print()

        # Show storage comparison
        if os.path.exists(output_path):
            parquet_size = sum(
                os.path.getsize(os.path.join(output_path, f))
                for f in os.listdir(output_path)
                if os.path.isfile(os.path.join(output_path, f))
            ) / (1024**3)  # Convert to GB

            print(f"Parquet size: ~{parquet_size:.2f} GB")
            print()
            print("Benefits:")
            print("  ✓ 4-5x storage compression vs JSON")
            print("  ✓ 10x+ faster queries")
            print("  ✓ Efficient columnar storage")
            print("  ✓ Built-in schema enforcement")
            print()

        return True

    except Exception as e:
        print()
        print("=" * 70)
        print("CONVERSION FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        print()
        return False

    finally:
        spark.stop()


if __name__ == "__main__":
    success = convert_json_to_parquet()
    sys.exit(0 if success else 1)
