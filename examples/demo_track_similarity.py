"""
Track Similarity Demo
Task 3: Compare tracks using different similarity methods
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.data_loader import load_playlists_from_parquet
from src.similarity.track_similarity import TrackSimilarity


def main():
    print("=" * 70)
    print("TRACK SIMILARITY DEMO (Task 3)")
    print("=" * 70)
    print()

    # Load sample playlists
    print("Loading sample playlists...")
    playlists, spark = load_playlists_from_parquet(limit=10)

    if not playlists or not playlists[0]["tracks"]:
        print("ERROR: No playlists with tracks found")
        spark.stop()
        return

    # ================================================================
    # Method 1: Feature-Based Similarity
    # ================================================================
    print("METHOD 1: Feature-Based Similarity")
    print("-" * 70)
    print("Uses track metadata (artist, duration, album)")
    print()

    track_sim = TrackSimilarity(method="feature_based")

    # Compare first tracks from first two playlists
    t1 = playlists[0]["tracks"][0]
    t2 = playlists[1]["tracks"][0] if len(playlists) > 1 else playlists[0]["tracks"][1]

    print(f"Track 1:")
    print(f"  Name: {t1['track_name']}")
    print(f"  Artist: {t1['artist_name']}")
    print(f"  Album: {t1.get('album_name', 'N/A')}")
    print(f"  Duration: {t1['duration_ms'] / 1000:.1f}s")
    print()

    print(f"Track 2:")
    print(f"  Name: {t2['track_name']}")
    print(f"  Artist: {t2['artist_name']}")
    print(f"  Album: {t2.get('album_name', 'N/A')}")
    print(f"  Duration: {t2['duration_ms'] / 1000:.1f}s")
    print()

    similarity = track_sim.feature_based_similarity(t1, t2)
    print(f"Similarity Score: {similarity:.4f}")
    print()

    # Explain the score
    print("Score Breakdown:")
    artist_match = 1.0 if t1["artist_name"] == t2["artist_name"] else 0.0
    print(f"  Artist match: {artist_match:.4f} (weight: 0.45)")

    duration_sim = track_sim._normalize_diff(
        t1["duration_ms"], t2["duration_ms"], 300000
    )
    print(f"  Duration similarity: {duration_sim:.4f} (weight: 0.35)")

    album_match = 1.0 if t1.get("album_name") == t2.get("album_name") else 0.0
    print(f"  Album match: {album_match:.4f} (weight: 0.20)")
    print()

    # ================================================================
    # Method 2: Collaborative Filtering (optional)
    # ================================================================
    print("METHOD 2: Collaborative Filtering")
    print("-" * 70)
    print("Uses playlist co-occurrence patterns")
    print()

    response = input("Build collaborative model? (This may take time) (y/n): ")
    if response.lower() == "y":
        print()
        print("Loading more playlists for collaborative filtering...")
        playlists_large, _ = load_playlists_from_parquet(sample_fraction=0.05)

        track_sim_collab = TrackSimilarity(method="collaborative")
        track_sim_collab.fit_collaborative(playlists_large)
        print()

        # Find similar tracks
        t1_uri = t1["track_uri"]
        if t1_uri in track_sim_collab.track_to_idx:
            print(f"Finding tracks similar to: {t1['track_name']}")
            print()

            # Compare different metrics
            print("Comparing similarity metrics:")
            print("-" * 70)
            print()

            similar_jaccard = track_sim_collab.find_similar_tracks_collaborative(
                t1_uri, n=5, metric="jaccard"
            )
            similar_cosine = track_sim_collab.find_similar_tracks_collaborative(
                t1_uri, n=5, metric="cosine"
            )
            similar_hybrid = track_sim_collab.find_similar_tracks_hybrid(
                t1_uri, n=5, alpha=0.6
            )

            print("Top 5 Similar Tracks (Jaccard):")
            for i, (uri, score, name, artist) in enumerate(similar_jaccard, 1):
                print(f"  {i}. {name[:40]:40s} | {score:.4f}")
            print()

            print("Top 5 Similar Tracks (Cosine):")
            for i, (uri, score, name, artist) in enumerate(similar_cosine, 1):
                print(f"  {i}. {name[:40]:40s} | {score:.4f}")
            print()

            print("Top 5 Similar Tracks (HYBRID ⭐ - 0.6×cosine + 0.4×jaccard):")
            for i, (uri, hybrid_score, jac, cos, name, artist) in enumerate(
                similar_hybrid, 1
            ):
                print(
                    f"  {i}. {name[:40]:40s} | {hybrid_score:.4f} (J:{jac:.4f} C:{cos:.4f})"
                )
            print()
            print("Note: Hybrid combines strengths of both metrics!")
            print()
        else:
            print("Track not found in collaborative model")
            print()

    # ================================================================
    # Compare Multiple Tracks
    # ================================================================
    print("COMPARING MULTIPLE TRACKS")
    print("-" * 70)

    track_sim = TrackSimilarity(method="feature_based")
    reference_track = playlists[0]["tracks"][0]

    print(
        f"Reference: {reference_track['track_name']} by {reference_track['artist_name']}"
    )
    print()
    print("Comparing with other tracks:")
    print()

    # Get first 5 tracks from playlist
    tracks_to_compare = playlists[0]["tracks"][1:6]

    for i, track in enumerate(tracks_to_compare, 1):
        sim = track_sim.feature_based_similarity(reference_track, track)
        print(f"{i}. {track['track_name'][:40]:40s} | Score: {sim:.4f}")

    print()

    # Cleanup
    spark.stop()

    print("=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
