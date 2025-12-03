"""
Complete Pipeline Demo
Runs all tasks in sequence: Download → Convert → Stats → Similarity → Continuation
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.downloader import download_dataset
from src.data.converter import convert_json_to_parquet
from src.data.statistics import generate_statistics
from src.utils.data_loader import load_playlists_from_parquet
from src.similarity.track_similarity import TrackSimilarity
from src.similarity.playlist_similarity import PlaylistSimilarity
from src.similarity.playlist_continuation import PlaylistContinuation


def main():
    print("=" * 70)
    print("MILLION PLAYLIST DATASET - COMPLETE PIPELINE")
    print("=" * 70)
    print()

    # ================================================================
    # Step 1: Download Dataset (optional - skip if already downloaded)
    # ================================================================
    print("STEP 1: Download Dataset")
    print("-" * 70)
    response = input(
        "Download dataset from Kaggle? (y/n, press n if already downloaded): "
    )
    if response.lower() == "y":
        download_dataset()
    else:
        print("Skipping download")
    print()

    # ================================================================
    # Step 2: Convert to Parquet
    # ================================================================
    print("STEP 2: Convert JSON to Parquet")
    print("-" * 70)
    success = convert_json_to_parquet()
    if not success:
        print("ERROR: Conversion failed. Exiting.")
        return
    print()

    # ================================================================
    # Step 3: Generate Statistics
    # ================================================================
    print("STEP 3: Generate Statistical Analysis")
    print("-" * 70)
    stats = generate_statistics()
    if not stats:
        print("ERROR: Statistics generation failed. Exiting.")
        return
    print()

    # ================================================================
    # Step 4: Load Sample Data
    # ================================================================
    print("STEP 4: Load Sample Playlists")
    print("-" * 70)
    playlists, spark = load_playlists_from_parquet(limit=10)
    print()

    if len(playlists) < 2:
        print("ERROR: Not enough playlists loaded")
        spark.stop()
        return

    # ================================================================
    # Step 5: Track Similarity Demo
    # ================================================================
    print("STEP 5: Track Similarity Demo (Task 3)")
    print("-" * 70)

    track_sim = TrackSimilarity(method="feature_based")

    P = playlists[0]
    Q = playlists[1]

    if P["tracks"] and Q["tracks"]:
        t1 = P["tracks"][0]
        t2 = Q["tracks"][0]

        print(f"Track 1: {t1['track_name']} by {t1['artist_name']}")
        print(f"Track 2: {t2['track_name']} by {t2['artist_name']}")
        print()

        similarity = track_sim.feature_based_similarity(t1, t2)
        print(f"Similarity Score: {similarity:.4f}")

        if similarity > 0.7:
            interpretation = "Very similar tracks"
        elif similarity > 0.4:
            interpretation = "Moderately similar tracks"
        else:
            interpretation = "Different tracks"

        print(f"Interpretation: {interpretation}")
    print()

    # ================================================================
    # Step 6: Playlist Similarity Demo
    # ================================================================
    print("STEP 6: Playlist Similarity Demo (Task 4)")
    print("-" * 70)

    playlist_sim = PlaylistSimilarity(method="feature_based")

    print(f"Playlist 1: {P.get('name', 'Untitled')} ({len(P['tracks'])} tracks)")
    print(f"Playlist 2: {Q.get('name', 'Untitled')} ({len(Q['tracks'])} tracks)")
    print()

    pl_similarity = playlist_sim.feature_based_similarity(P, Q)
    print(f"Playlist Similarity Score: {pl_similarity:.4f}")

    if pl_similarity > 0.6:
        interpretation = "Very similar playlists"
    elif pl_similarity > 0.3:
        interpretation = "Moderately similar playlists"
    else:
        interpretation = "Different playlists"

    print(f"Interpretation: {interpretation}")
    print()

    # ================================================================
    # Step 7: Playlist Continuation Demo
    # ================================================================
    print("STEP 7: Playlist Continuation Demo (Task 5)")
    print("-" * 70)

    continuation = PlaylistContinuation()

    print(f"Input Playlist: {P.get('name', 'Untitled')} ({len(P['tracks'])} tracks)")
    print()

    # Use tracks from second playlist as candidates
    candidates = Q["tracks"][: min(10, len(Q["tracks"]))]
    print(f"Evaluating {len(candidates)} candidate tracks...")
    print()

    best_track, score = continuation.suggest_track(P, candidates)

    if best_track:
        print("RECOMMENDATION:")
        print(f"  Track: {best_track['track_name']}")
        print(f"  Artist: {best_track['artist_name']}")
        print(f"  Album: {best_track.get('album_name', 'N/A')}")
        print(f"  Fit Score: {score:.4f}")

        if score > 0.7:
            interpretation = "Excellent fit"
        elif score > 0.5:
            interpretation = "Good fit"
        else:
            interpretation = "Moderate fit"

        print(f"  Quality: {interpretation}")
    print()

    # ================================================================
    # Cleanup
    # ================================================================
    spark.stop()

    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print()
    print("Summary:")
    print("  ✓ Dataset processed")
    print("  ✓ Statistics generated (see output/ directory)")
    print("  ✓ Similarity algorithms demonstrated")
    print("  ✓ Playlist continuation tested")
    print()


if __name__ == "__main__":
    main()
