"""
Data Pipeline Orchestrator
Manages the complete data processing pipeline from raw data to recommendations
"""

import os
import sys
import argparse
import time
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.data.downloader import download_dataset
from src.data.converter import convert_json_to_parquet
from src.data.statistics import generate_statistics
from src.utils.data_loader import load_playlists_from_parquet


class PipelineOrchestrator:
    """
    Orchestrates the complete data processing pipeline.

    Pipeline Stages:
    1. Data Ingestion (download)
    2. Data Transformation (JSON → Parquet)
    3. Statistical Analysis
    4. Model Training (optional)
    5. Cache Warming (optional)
    """

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.start_time = None
        self.stage_times = {}

    def log(self, message, level="INFO"):
        """Log a message with timestamp"""
        if self.verbose:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] [{level}] {message}")

    def stage_timer_start(self, stage_name):
        """Start timing a pipeline stage"""
        self.log(f"Starting stage: {stage_name}", "STAGE")
        return time.time()

    def stage_timer_end(self, stage_name, start_time):
        """End timing a pipeline stage"""
        elapsed = time.time() - start_time
        self.stage_times[stage_name] = elapsed
        self.log(f"Completed stage: {stage_name} ({elapsed:.2f}s)", "STAGE")

    def check_artifact(self, artifact_path, artifact_name):
        """Check if an artifact exists"""
        exists = os.path.exists(artifact_path)
        if exists:
            self.log(f"✓ Artifact exists: {artifact_name} at {artifact_path}", "CHECK")
        else:
            self.log(f"✗ Artifact missing: {artifact_name} at {artifact_path}", "CHECK")
        return exists

    def run_stage_1_ingestion(self, skip_if_exists=True):
        """
        Stage 1: Data Ingestion
        Downloads raw JSON data from Kaggle

        Artifact: data/*.json (35GB)
        """
        stage_name = "Stage 1: Data Ingestion"
        start = self.stage_timer_start(stage_name)

        # Check if data already exists
        if skip_if_exists and os.path.exists(config.DATA_PATH):
            json_files = [
                f for f in os.listdir(config.DATA_PATH) if f.endswith(".json")
            ]
            if json_files:
                self.log(
                    f"Data already exists ({len(json_files)} files), skipping download"
                )
                self.stage_timer_end(stage_name, start)
                return True

        # Download data
        self.log("Downloading dataset from Kaggle...")
        path = download_dataset()

        success = path is not None
        self.stage_timer_end(stage_name, start)
        return success

    def run_stage_2_transformation(self, skip_if_exists=True):
        """
        Stage 2: Data Transformation
        Converts JSON to optimized Parquet format

        Input: data/*.json (35GB)
        Artifact: mpd_parquet/*.parquet (8GB)
        """
        stage_name = "Stage 2: Data Transformation"
        start = self.stage_timer_start(stage_name)

        # Check if Parquet already exists
        if skip_if_exists and self.check_artifact(
            config.PARQUET_DATA_PATH, "Parquet data"
        ):
            parquet_files = [
                f
                for f in os.listdir(config.PARQUET_DATA_PATH)
                if f.endswith(".parquet")
            ]
            if parquet_files:
                self.log("Parquet data already exists, skipping conversion")
                self.stage_timer_end(stage_name, start)
                return True

        # Convert to Parquet
        self.log("Converting JSON to Parquet...")
        success = convert_json_to_parquet(show_preview=False)

        self.stage_timer_end(stage_name, start)
        return success

    def run_stage_3_statistics(self, force_regenerate=False):
        """
        Stage 3: Statistical Analysis
        Generates descriptive statistics and visualizations

        Input: mpd_parquet/*.parquet
        Artifact: output/*.png (5 files, ~5MB)
        """
        stage_name = "Stage 3: Statistical Analysis"
        start = self.stage_timer_start(stage_name)

        # Check if statistics already exist
        if not force_regenerate:
            required_plots = [
                "artist_diversity_distribution.png",
                "followers_log_distribution.png",
                "playlist_length_distribution.png",
                "top_artists.png",
                "top_tracks.png",
            ]

            all_exist = all(
                os.path.exists(os.path.join(config.OUTPUT_DIR, plot))
                for plot in required_plots
            )

            if all_exist:
                self.log("Statistics already generated, skipping")
                self.stage_timer_end(stage_name, start)
                return True

        # Generate statistics
        self.log("Generating statistical analysis...")
        stats = generate_statistics(show_plots=False)

        success = stats is not None
        self.stage_timer_end(stage_name, start)
        return success

    def run_stage_4_model_training(self, sample_fraction=0.10):
        """
        Stage 4: Model Training (Optional)
        Trains collaborative filtering models

        Input: mpd_parquet/*.parquet
        Artifact: models/*.pkl (~500MB)
        """
        stage_name = "Stage 4: Model Training"
        start = self.stage_timer_start(stage_name)

        self.log(f"Training models on {sample_fraction * 100:.0f}% of data...")

        try:
            from src.similarity.track_similarity import TrackSimilarity
            from src.similarity.playlist_similarity import PlaylistSimilarity
            import pickle

            # Load sample data
            playlists, spark = load_playlists_from_parquet(
                sample_fraction=sample_fraction
            )

            # Train track similarity model
            self.log("Training track similarity model...")
            track_model = TrackSimilarity(method="collaborative")
            track_model.fit_collaborative(playlists)

            # Save model
            model_path = os.path.join("models", "track_similarity.pkl")
            with open(model_path, "wb") as f:
                pickle.dump(
                    {
                        "track_to_playlists": track_model.track_to_playlists,
                        "track_to_idx": track_model.track_to_idx,
                        "idx_to_track": track_model.idx_to_track,
                        "track_data": track_model.track_data,
                        "matrix": track_model.track_playlist_matrix,
                    },
                    f,
                )
            self.log(f"✓ Saved track similarity model to {model_path}")

            # Train playlist similarity model
            self.log("Training playlist similarity model...")
            playlist_model = PlaylistSimilarity(method="overlap")
            playlist_model.fit_overlap(playlists)

            # Save model
            model_path = os.path.join("models", "playlist_similarity.pkl")
            with open(model_path, "wb") as f:
                pickle.dump(
                    {
                        "playlist_tracks": playlist_model.playlist_tracks,
                        "playlist_to_idx": playlist_model.playlist_to_idx,
                        "idx_to_playlist": playlist_model.idx_to_playlist,
                        "matrix": playlist_model.playlist_track_matrix,
                    },
                    f,
                )
            self.log(f"✓ Saved playlist similarity model to {model_path}")

            spark.stop()

            success = True
        except Exception as e:
            self.log(f"Model training failed: {e}", "ERROR")
            success = False

        self.stage_timer_end(stage_name, start)
        return success

    def run_full_pipeline(self, skip_existing=True, train_models=False):
        """
        Execute the complete data pipeline

        Args:
            skip_existing: Skip stages if artifacts already exist
            train_models: Whether to train and save collaborative models
        """
        self.log("=" * 70)
        self.log("DATA PIPELINE ORCHESTRATOR")
        self.log("=" * 70)
        self.log("")

        self.start_time = time.time()

        # Stage 1: Data Ingestion
        if not self.run_stage_1_ingestion(skip_if_exists=skip_existing):
            self.log("Pipeline failed at Stage 1", "ERROR")
            return False

        # Stage 2: Data Transformation
        if not self.run_stage_2_transformation(skip_if_exists=skip_existing):
            self.log("Pipeline failed at Stage 2", "ERROR")
            return False

        # Stage 3: Statistical Analysis
        if not self.run_stage_3_statistics(force_regenerate=not skip_existing):
            self.log("Pipeline failed at Stage 3", "ERROR")
            return False

        # Stage 4: Model Training (optional)
        if train_models:
            if not self.run_stage_4_model_training():
                self.log("Pipeline failed at Stage 4", "ERROR")
                return False
        else:
            self.log("Skipping Stage 4: Model Training (use --train-models to enable)")

        # Pipeline complete
        total_time = time.time() - self.start_time

        self.log("")
        self.log("=" * 70)
        self.log("PIPELINE COMPLETE")
        self.log("=" * 70)
        self.log(f"Total execution time: {total_time:.2f}s")
        self.log("")
        self.log("Stage Breakdown:")
        for stage, duration in self.stage_times.items():
            self.log(f"  {stage}: {duration:.2f}s")
        self.log("")

        # Show artifact summary
        self.log("Stored Artifacts:")
        self.check_artifact(config.PARQUET_DATA_PATH, "Parquet data")
        self.check_artifact(config.OUTPUT_DIR, "Statistics")
        self.check_artifact("models", "Models")
        self.log("")

        return True


def main():
    parser = argparse.ArgumentParser(
        description="Data Pipeline Orchestrator for Million Playlist Dataset"
    )

    parser.add_argument(
        "--mode",
        choices=["full", "incremental", "stats-only"],
        default="full",
        help="Pipeline execution mode",
    )

    parser.add_argument(
        "--train-models",
        action="store_true",
        help="Train and save collaborative filtering models",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-execution of all stages (ignore existing artifacts)",
    )

    parser.add_argument("--quiet", action="store_true", help="Suppress verbose output")

    args = parser.parse_args()

    # Create orchestrator
    orchestrator = PipelineOrchestrator(verbose=not args.quiet)

    # Execute pipeline
    if args.mode == "full":
        success = orchestrator.run_full_pipeline(
            skip_existing=not args.force, train_models=args.train_models
        )
    elif args.mode == "incremental":
        orchestrator.log("Incremental mode not yet implemented", "ERROR")
        success = False
    elif args.mode == "stats-only":
        success = orchestrator.run_stage_3_statistics(force_regenerate=True)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
