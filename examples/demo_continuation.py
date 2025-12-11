"""
Playlist Continuation Demo
Task 5: Recommend tracks to extend a playlist
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.data_loader import load_playlists_from_parquet
from src.similarity.playlist_continuation import PlaylistContinuation


def main():
    print("=" * 70)
    print("PLAYLIST CONTINUATION DEMO (Task 5)")
    print("=" * 70)
    print()

    # Load sample playlists
    print("Loading sample playlists...")
    playlists, spark = load_playlists_from_parquet(limit=10)

    if len(playlists) < 2:
        print("ERROR: Need at least 2 playlists")
        spark.stop()
        return

    continuation = PlaylistContinuation()

    # ================================================================
    # Example 1: Single Recommendation
    # ================================================================
    print("EXAMPLE 1: Single Track Recommendation")
    print("-" * 70)

    input_playlist = playlists[0]
    candidate_pool = playlists[1]["tracks"][:20]  # Use tracks from another playlist

    print(f"Input Playlist: {input_playlist.get('name', 'Untitled')}")
    print(f"Number of tracks: {len(input_playlist['tracks'])}")
    print()
    print("Current tracks:")
    for i, track in enumerate(input_playlist["tracks"][:5], 1):
        print(f"  {i}. {track['track_name']} by {track['artist_name']}")
    if len(input_playlist["tracks"]) > 5:
        print(f"  ... and {len(input_playlist['tracks']) - 5} more")
    print()

    print(f"Evaluating {len(candidate_pool)} candidate tracks...")
    print()

    best_track, score = continuation.suggest_track(input_playlist, candidate_pool)

    if best_track:
        print("RECOMMENDED TRACK:")
        print("-" * 70)
        print(f"  Track: {best_track['track_name']}")
        print(f"  Artist: {best_track['artist_name']}")
        print(f"  Album: {best_track.get('album_name', 'N/A')}")
        print(f"  Duration: {best_track['duration_ms'] / 1000:.1f}s")
        print(f"  Fit Score: {score:.4f}")
        print()

        if score > 0.7:
            quality = "Excellent fit - Highly recommended"
        elif score > 0.5:
            quality = "Good fit - Recommended"
        elif score > 0.3:
            quality = "Moderate fit - Consider"
        else:
            quality = "Low fit - May not match playlist style"

        print(f"  Quality: {quality}")
        print()

        # Get explanation
        explanation = continuation.explain_recommendation(input_playlist, best_track)
        print("  Why this track?")
        for reason in explanation["reasons"]:
            print(f"    • {reason}")
        print()

    # ================================================================
    # Example 2: Multiple Recommendations
    # ================================================================
    print("EXAMPLE 2: Top 5 Recommendations")
    print("-" * 70)

    top_recommendations = continuation.suggest_track(
        input_playlist, candidate_pool, top_n=5
    )

    print("Top 5 recommended tracks:")
    print()
    for i, (track, score) in enumerate(top_recommendations, 1):
        print(
            f"{i}. {track['track_name'][:40]:40s} by {track['artist_name'][:20]:20s} | Score: {score:.4f}"
        )
    print()

    # ================================================================
    # Example 3: Recommendations with Filtering
    # ================================================================
    print("EXAMPLE 3: Smart Recommendations from Large Pool")
    print("-" * 70)

    # Create larger candidate pool
    large_pool = []
    for playlist in playlists[1:]:
        large_pool.extend(playlist["tracks"])

    print(f"Input Playlist: {input_playlist.get('name', 'Untitled')}")
    print(f"Candidate Pool: {len(large_pool)} tracks")
    print()

    recommendations = continuation.suggest_from_pool(
        input_playlist, large_pool, top_n=5, exclude_existing=True
    )

    print("Top 5 Recommendations (excluding duplicates):")
    print("-" * 70)
    for i, (track, score, reason) in enumerate(recommendations, 1):
        print(f"\n{i}. {track['track_name']}")
        print(f"   Artist: {track['artist_name']}")
        print(f"   Score: {score:.4f}")
        print(f"   Reason: {reason}")
    print()

    # ================================================================
    # Example 4: Compare Candidates
    # ================================================================
    print("EXAMPLE 4: Detailed Candidate Analysis")
    print("-" * 70)

    print(f"Analyzing fit for different candidate tracks:")
    print()

    # Select 3 diverse candidates
    candidates = candidate_pool[:3]

    for i, candidate in enumerate(candidates, 1):
        score = continuation.suggest_track(input_playlist, [candidate])[1]
        explanation = continuation.explain_recommendation(input_playlist, candidate)

        print(f"Candidate {i}: {candidate['track_name']} by {candidate['artist_name']}")
        print(f"  Fit Score: {score:.4f}")
        print(f"  Most similar to: {explanation['most_similar_track']['track_name']}")
        print(f"    (similarity: {explanation['max_similarity']:.4f})")
        print(f"  Reasons: {', '.join(explanation['reasons'])}")
        print()

    # ================================================================
    # Example 5: Collaborative Filtering (NEW - Kane's Enhancement)
    # ================================================================
    print("EXAMPLE 5: Collaborative Filtering with Sequential Patterns")
    print("-" * 70)
    print("Uses hybrid playlist similarity + Markov chain transitions")
    print()

    response_collab = input("Build collaborative model? (requires more data) (y/n): ")
    if response_collab.lower() == "y":
        print()
        print("Loading more playlists for collaborative filtering...")
        playlists_large, _ = load_playlists_from_parquet(sample_fraction=0.05)

        continuation_collab = PlaylistContinuation()
        continuation_collab.fit_collaborative(playlists_large)
        print()

        # Use first half of a playlist as input
        test_pl = playlists_large[5]
        track_uris = [t["track_uri"] for t in test_pl["tracks"]]
        partial_tracks = track_uris[: len(track_uris) // 2]

        print(f"Test Playlist: {test_pl.get('name', 'Untitled')}")
        print(f"  Total tracks: {len(track_uris)}")
        print(f"  Using first {len(partial_tracks)} tracks as input")
        print()

        # Generate recommendations
        recommendations = continuation_collab.recommend_tracks_collaborative(
            partial_playlist={"tracks": partial_tracks},
            n_similar=30,
            n_recommendations=5,
            use_transitions=True,
            position_weight=True,
        )

        print("Top 5 Collaborative Filtering Recommendations:")
        print("-" * 70)
        for i, (uri, score, name, artist, count) in enumerate(recommendations, 1):
            print(f"\n{i}. {name}")
            print(f"   Artist: {artist}")
            print(f"   Score: {score:.4f}")
            print(f"   Appears in {count} similar playlists")

        print()
        print("How it works:")
        print(
            "  ✓ Finds similar playlists using HYBRID similarity (0.6×cosine + 0.4×jaccard)"
        )
        print("  ✓ Collects tracks from similar playlists")
        print("  ✓ Adds bonus for sequential patterns (what tracks follow which)")
        print("  ✓ Weights by track position (earlier tracks matter more)")
        print()

        # Compare with feature-based
        print("COMPARISON: Feature-based vs Collaborative Filtering")
        print("-" * 70)
        continuation_feature = PlaylistContinuation()
        candidates_for_comparison = []
        for pl in playlists_large[10:20]:
            for t in pl["tracks"][:5]:
                if t["track_uri"] not in partial_tracks:
                    candidates_for_comparison.append(t)
                    if len(candidates_for_comparison) >= 50:
                        break
            if len(candidates_for_comparison) >= 50:
                break

        if candidates_for_comparison:
            feature_recs = continuation_feature.suggest_track(
                {"tracks": [t for t in test_pl["tracks"][: len(partial_tracks)]]},
                candidates_for_comparison,
                top_n=3,
            )

            print("\nFeature-based Top 3:")
            for i, (track, score) in enumerate(feature_recs, 1):
                print(f"  {i}. {track['track_name'][:40]:40s} | {score:.4f}")

            print("\nCollaborative Filtering Top 3:")
            for i, (uri, score, name, artist, count) in enumerate(
                recommendations[:3], 1
            ):
                print(f"  {i}. {name[:40]:40s} | {score:.4f}")

            print()
            print(
                "Note: Collaborative filtering leverages patterns from ALL playlists!"
            )
            print()

    # Cleanup
    spark.stop()

    print("=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)
    print()
    print("Key Takeaways:")
    print("  • Playlist continuation recommends tracks that fit the playlist's style")
    print("  • Feature-based: Uses track metadata similarity")
    print("  • Collaborative filtering: Uses patterns from similar playlists")
    print("  • Hybrid approach combines multiple similarity metrics")
    print("  • Sequential patterns capture track transition probabilities")
    print()


if __name__ == "__main__":
    main()
