"""
Data loading utilities for Million Playlist Dataset
"""

import os
import sys
from typing import List, Dict, Tuple, Optional, Any
from pyspark.sql import SparkSession

from pyspark.sql.functions import explode

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import config


def create_spark_session(
    app_name: str = "MPD_Analysis", memory: str = "4g"
) -> SparkSession:
    """
    Create Spark session with optimized configuration.

    Args:
        app_name: Name for the Spark application
        memory: Driver memory (e.g., "4g", "8g")

    Returns:
        SparkSession
    """
    builder = SparkSession.builder.appName(app_name)

    # Apply configuration
    spark_config = config.SPARK_CONFIG.copy()
    spark_config["spark.driver.memory"] = memory

    for key, value in spark_config.items():
        builder = builder.config(key, value)

    return builder.getOrCreate()


def load_playlists_from_parquet(
    spark: Optional[SparkSession] = None,
    limit: Optional[int] = None,
    sample_fraction: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], SparkSession]:
    """
    Load playlists from Parquet file and convert to Python dictionaries.

    Args:
        spark: SparkSession (creates new one if None)
        limit: Maximum number of playlists to load
        sample_fraction: Fraction of playlists to sample (e.g., 0.1 for 10%)

    Returns:
        tuple: (playlists, spark_session)
            playlists: List of playlist dictionaries
            spark_session: SparkSession used (for cleanup)
    """
    # Validate Parquet data exists
    if not os.path.exists(config.PARQUET_DATA_PATH):
        print(f"ERROR: Parquet data not found at {config.PARQUET_DATA_PATH}")
        print()
        print("Please run:")
        print("  1. python src/data/downloader.py")
        print("  2. python src/data/converter.py")
        print()
        raise FileNotFoundError(f"Parquet data not found")

    # Create Spark session if needed
    created_spark = False
    if spark is None:
        spark = create_spark_session()
        created_spark = True

    # Load Parquet
    print(f"Loading playlists from {config.PARQUET_DATA_PATH}...")
    df = spark.read.parquet(config.PARQUET_DATA_PATH)

    # Explode playlists
    playlists_df = df.select(explode("playlists").alias("pl"))

    # Apply sampling if requested
    if sample_fraction:
        print(f"Sampling {sample_fraction * 100:.1f}% of playlists...")
        playlists_df = playlists_df.sample(fraction=sample_fraction, seed=42)

    # Apply limit if requested
    if limit:
        playlists_df = playlists_df.limit(limit)

    # Collect and convert to Python dictionaries
    print("Converting to Python format...")
    playlists = []
    for row in playlists_df.collect():
        pl = row.pl.asDict(recursive=True)
        playlists.append(pl)

    print(f"✓ Loaded {len(playlists):,} playlists")
    print()

    return playlists, spark


def load_sample_playlists(n: int = 10) -> List[Dict[str, Any]]:
    """
    Convenience function to load a small sample of playlists.

    Args:
        n: Number of playlists to load

    Returns:
        list: List of playlist dictionaries
    """
    playlists, spark = load_playlists_from_parquet(limit=n)
    spark.stop()
    return playlists


def get_dataset_statistics(spark: Optional[SparkSession] = None) -> Dict[str, Any]:
    """
    Get high-level statistics about the dataset.

    Args:
        spark: SparkSession (creates new one if None)

    Returns:
        dict: Statistics dictionary
    """
    created_spark = False
    if spark is None:
        spark = create_spark_session()
        created_spark = True

    try:
        df = spark.read.parquet(config.PARQUET_DATA_PATH)
        playlists_df = df.select(explode("playlists").alias("pl"))

        total_playlists = playlists_df.count()

        # Get sample for detailed stats
        sample = playlists_df.limit(1000).collect()
        avg_tracks = sum(len(row.pl.tracks) for row in sample) / len(sample)

        stats = {
            "total_playlists": total_playlists,
            "avg_tracks_per_playlist": round(avg_tracks, 2),
            "parquet_path": config.PARQUET_DATA_PATH,
        }

        return stats

    finally:
        if created_spark:
            spark.stop()
