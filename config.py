"""
Configuration file for Million Playlist Dataset project
INFO-H600 - Computing Foundations of Data Sciences
"""

import os

# Base directory for the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# Dataset Path Configuration
# ============================================================


def get_data_path():
    """
    Auto-detect or manually set the path to the dataset.
    Tries multiple common locations.
    """
    # Option 1: Check for manual override
    manual_path = os.environ.get("MPD_DATA_PATH")
    if manual_path and os.path.exists(manual_path):
        return manual_path

    # Option 2: Try kagglehub cache (common location after download)
    home = os.path.expanduser("~")
    kaggle_cache = os.path.join(
        home,
        ".cache",
        "kagglehub",
        "datasets",
        "himanshuwagh",
        "spotify-million",
        "versions",
        "1",
        "data",
    )
    if os.path.exists(kaggle_cache):
        return kaggle_cache

    # Option 3: Check local data directory
    local_data = os.path.join(BASE_DIR, "data")
    if os.path.exists(local_data) and os.listdir(local_data):
        return local_data

    # Fallback: return local data directory (will be created if needed)
    return local_data


# ============================================================
# Path Constants
# ============================================================

# Raw JSON data path
DATA_PATH = get_data_path()
JSON_DATA_PATH = os.path.join(DATA_PATH, "*.json")

# Processed Parquet data
PARQUET_DATA_PATH = os.path.join(BASE_DIR, "mpd_parquet")

# Output directory for visualizations and results
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Create directories if they don't exist
os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(PARQUET_DATA_PATH, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Spark Configuration
# ============================================================

SPARK_CONFIG = {
    "spark.driver.memory": "8g",
    "spark.executor.memory": "8g",
    "spark.driver.maxResultSize": "6g",
    "spark.sql.shuffle.partitions": "200",
    "spark.default.parallelism": "6",
    "spark.sql.adaptive.enabled": "true",
    "spark.sql.adaptive.coalescePartitions.enabled": "true",
    "spark.memory.fraction": "0.6",
    "spark.memory.storageFraction": "0.3",
    "spark.sql.parquet.columnarReaderBatchSize": "512",
    # Java 18+ compatibility: Disable security manager
    "spark.driver.extraJavaOptions": "-Djava.security.manager=allow",
    "spark.executor.extraJavaOptions": "-Djava.security.manager=allow",
}

# ============================================================
# Similarity Algorithm Parameters
# ============================================================

# Feature-based similarity weights (Ricou's approach)
FEATURE_WEIGHTS = {"artist": 0.45, "duration": 0.35, "album": 0.20}

# Maximum duration difference for normalization (5 minutes in milliseconds)
MAX_DURATION_DIFF = 300000

# Collaborative filtering parameters (Kane's approach)
COLLAB_PARAMS = {
    "sample_fraction": 0.12,  # Use 12% of dataset for efficiency
    "min_track_occurrences": 2,  # Minimum playlists a track must appear in
    "similarity_threshold": 0.1,  # Minimum similarity score to consider
}

# ============================================================
# Helper Functions
# ============================================================


def download_dataset():
    """Download dataset from Kaggle using kagglehub"""
    try:
        import kagglehub

        path = kagglehub.dataset_download("himanshuwagh/spotify-million")
        print(f"Dataset downloaded to: {path}")
        return path
    except ImportError:
        print("ERROR: kagglehub not installed")
        print("Install with: pip install kagglehub")
        return None
    except Exception as e:
        print(f"ERROR downloading dataset: {e}")
        return None


def print_config():
    """Print current configuration for debugging"""
    print("=" * 70)
    print("CONFIGURATION")
    print("=" * 70)
    print(f"Base Directory: {BASE_DIR}")
    print(f"Data Path: {DATA_PATH}")
    print(f"Parquet Path: {PARQUET_DATA_PATH}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"Data exists: {os.path.exists(DATA_PATH)}")
    print(f"Parquet exists: {os.path.exists(PARQUET_DATA_PATH)}")
    print("=" * 70)


if __name__ == "__main__":
    print_config()
