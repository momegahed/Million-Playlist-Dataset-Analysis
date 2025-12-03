"""
Statistical Analysis and Visualization for Million Playlist Dataset
Task 2: Generate descriptive statistics and visualizations
"""

import os
import sys
from typing import Optional, Dict, Any
from pyspark.sql import SparkSession
from pyspark.sql.functions import explode, col, count, size, log1p, array_distinct
import pandas as pd
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import config


def create_spark_session(app_name: str = "MPD_Statistics") -> SparkSession:
    """Create Spark session for statistical analysis"""
    builder = SparkSession.builder.appName(app_name)
    for key, value in config.SPARK_CONFIG.items():
        builder = builder.config(key, value)
    return builder.getOrCreate()


def generate_statistics(
    output_dir: Optional[str] = None, show_plots: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Generate comprehensive statistical analysis and visualizations.

    Creates 5 figures:
    1. Artist Diversity per Playlist
    2. Log-Distribution of Followers
    3. Distribution of Playlist Lengths
    4. Top 10 Most Frequent Artists
    5. Top 10 Most Popular Tracks

    Args:
        output_dir: Directory to save plots (default: config.OUTPUT_DIR)
        show_plots: Whether to display plots interactively

    Returns:
        dict: Dictionary containing computed statistics
    """
    print("=" * 70)
    print("STATISTICAL ANALYSIS")
    print("=" * 70)
    print()

    output_dir = output_dir or config.OUTPUT_DIR

    # Check if Parquet data exists
    if not os.path.exists(config.PARQUET_DATA_PATH):
        print("ERROR: Parquet data not found!")
        print(f"Expected at: {config.PARQUET_DATA_PATH}")
        print()
        print("Please run:")
        print("  1. python src/data/downloader.py")
        print("  2. python src/data/converter.py")
        print()
        return None

    # Create Spark session
    print("Creating Spark session...")
    spark = create_spark_session()
    print("✓ Spark session created")
    print()

    # Load Parquet data
    print(f"Loading Parquet data from: {config.PARQUET_DATA_PATH}")
    df = spark.read.parquet(config.PARQUET_DATA_PATH)
    print("✓ Data loaded")
    print()

    # Explode playlists and tracks
    print("Preparing data...")
    playlists_df = df.select(explode("playlists").alias("pl"))
    tracks_df = playlists_df.select(
        col("pl.pid"), explode("pl.tracks").alias("t"), col("pl.num_followers")
    )
    print("✓ Data prepared")
    print()

    stats = {}

    # ================================================================
    # 1. Artist Diversity per Playlist
    # ================================================================
    print("[1/5] Computing artist diversity...")

    artist_diversity_spark = playlists_df.select(
        col("pl.pid").alias("pid"),
        size(array_distinct(col("pl.tracks.artist_name"))).alias("artist_count"),
    )
    artist_diversity = artist_diversity_spark.toPandas()

    plt.figure(figsize=(14, 8))
    plt.hist(
        artist_diversity["artist_count"], bins=80, color="steelblue", edgecolor="black"
    )
    plt.title("Artist Diversity per Playlist", fontsize=16, fontweight="bold")
    plt.xlabel("Number of Unique Artists", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(output_dir, "artist_diversity_distribution.png")
    plt.savefig(output_path, dpi=300)
    print(f"  ✓ Saved: {output_path}")
    if show_plots:
        plt.show()
    plt.close()

    stats["artist_diversity"] = {
        "mean": float(artist_diversity["artist_count"].mean()),
        "median": float(artist_diversity["artist_count"].median()),
        "max": int(artist_diversity["artist_count"].max()),
    }

    # ================================================================
    # 2. Log-Distribution of Followers
    # ================================================================
    print("[2/5] Computing follower distribution...")

    followers_spark = playlists_df.select(
        log1p(col("pl.num_followers")).alias("log_followers")
    )
    followers = followers_spark.toPandas()

    plt.figure(figsize=(14, 8))
    plt.hist(followers["log_followers"], bins=80, color="coral", edgecolor="black")
    plt.title("Log-Distribution of Playlist Followers", fontsize=16, fontweight="bold")
    plt.xlabel("log(1 + Followers)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(output_dir, "followers_log_distribution.png")
    plt.savefig(output_path, dpi=300)
    print(f"  ✓ Saved: {output_path}")
    if show_plots:
        plt.show()
    plt.close()

    # ================================================================
    # 3. Distribution of Playlist Lengths
    # ================================================================
    print("[3/5] Computing playlist length distribution...")

    playlist_length_spark = playlists_df.select(
        size(col("pl.tracks")).alias("playlist_length")
    )
    playlist_length = playlist_length_spark.toPandas()

    plt.figure(figsize=(14, 8))
    plt.hist(
        playlist_length["playlist_length"],
        bins=80,
        color="mediumseagreen",
        edgecolor="black",
    )
    plt.title("Distribution of Playlist Lengths", fontsize=16, fontweight="bold")
    plt.xlabel("Number of Tracks", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(output_dir, "playlist_length_distribution.png")
    plt.savefig(output_path, dpi=300)
    print(f"  ✓ Saved: {output_path}")
    if show_plots:
        plt.show()
    plt.close()

    stats["playlist_length"] = {
        "mean": float(playlist_length["playlist_length"].mean()),
        "median": float(playlist_length["playlist_length"].median()),
        "max": int(playlist_length["playlist_length"].max()),
    }

    # ================================================================
    # 4. Top 10 Artists
    # ================================================================
    print("[4/5] Computing top artists...")

    top_artists_spark = (
        tracks_df.groupBy("t.artist_name")
        .agg(count("*").alias("count"))
        .orderBy(col("count").desc())
        .limit(10)
    )
    top_artists = top_artists_spark.toPandas()

    plt.figure(figsize=(12, 7))
    plt.barh(top_artists["artist_name"], top_artists["count"], color="mediumpurple")
    plt.gca().invert_yaxis()
    plt.title("Top 10 Most Frequent Artists", fontsize=16, fontweight="bold")
    plt.xlabel("Number of Appearances", fontsize=12)
    plt.ylabel("Artist", fontsize=12)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(output_dir, "top_artists.png")
    plt.savefig(output_path, dpi=300)
    print(f"  ✓ Saved: {output_path}")
    if show_plots:
        plt.show()
    plt.close()

    stats["top_artists"] = top_artists.to_dict("records")

    # ================================================================
    # 5. Top 10 Tracks
    # ================================================================
    print("[5/5] Computing top tracks...")

    top_tracks_spark = (
        tracks_df.groupBy("t.track_name", "t.artist_name")
        .agg(count("*").alias("count"))
        .orderBy(col("count").desc())
        .limit(10)
    )
    top_tracks = top_tracks_spark.toPandas()
    top_tracks["label"] = top_tracks["track_name"] + " – " + top_tracks["artist_name"]

    plt.figure(figsize=(12, 7))
    plt.barh(top_tracks["label"], top_tracks["count"], color="lightcoral")
    plt.gca().invert_yaxis()
    plt.title("Top 10 Most Popular Tracks", fontsize=16, fontweight="bold")
    plt.xlabel("Number of Appearances", fontsize=12)
    plt.ylabel("Track – Artist", fontsize=12)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(output_dir, "top_tracks.png")
    plt.savefig(output_path, dpi=300)
    print(f"  ✓ Saved: {output_path}")
    if show_plots:
        plt.show()
    plt.close()

    stats["top_tracks"] = top_tracks[["track_name", "artist_name", "count"]].to_dict(
        "records"
    )

    # Stop Spark
    spark.stop()

    print()
    print("=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"All visualizations saved to: {output_dir}")
    print()
    print("Summary Statistics:")
    print(f"  Avg unique artists per playlist: {stats['artist_diversity']['mean']:.2f}")
    print(f"  Avg tracks per playlist: {stats['playlist_length']['mean']:.2f}")
    print(
        f"  Most popular artist: {stats['top_artists'][0]['artist_name']} ({stats['top_artists'][0]['count']:,} appearances)"
    )
    print()

    return stats


if __name__ == "__main__":
    generate_statistics(show_plots=False)
