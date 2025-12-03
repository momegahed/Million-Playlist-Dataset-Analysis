"""
Dataset downloader for Million Playlist Dataset
Task 1: Big Dataset Handling
"""

import os
import sys
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import config


def download_dataset() -> Optional[str]:
    """
    Download the Million Playlist Dataset from Kaggle.

    Returns:
        str: Path to downloaded dataset, or None if failed
    """
    print("=" * 70)
    print("DOWNLOADING MILLION PLAYLIST DATASET")
    print("=" * 70)
    print()

    try:
        import kagglehub
    except ImportError:
        print("ERROR: kagglehub not installed")
        print()
        print("Install with:")
        print("  pip install kagglehub")
        print()
        return None

    try:
        print("Starting download from Kaggle...")
        print("Dataset: himanshuwagh/spotify-million")
        print()
        print("This will download ~5GB of data")
        print("Download location: ~/.cache/kagglehub/")
        print()

        path = kagglehub.dataset_download("himanshuwagh/spotify-million")

        print()
        print("=" * 70)
        print("DOWNLOAD COMPLETE")
        print("=" * 70)
        print(f"Dataset path: {path}")
        print()

        # Set environment variable for future use
        data_dir = os.path.join(path, "data")
        if os.path.exists(data_dir):
            print(f"JSON files location: {data_dir}")
            print()
            print("To use this dataset, set environment variable:")
            print(f"  export MPD_DATA_PATH={data_dir}")
            print()

        return path

    except Exception as e:
        print()
        print("=" * 70)
        print("DOWNLOAD FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        print()
        print("Please check:")
        print("1. Internet connection")
        print("2. Kaggle authentication (kaggle.json)")
        print("3. Disk space (~5GB needed)")
        print()
        return None


if __name__ == "__main__":
    download_dataset()
