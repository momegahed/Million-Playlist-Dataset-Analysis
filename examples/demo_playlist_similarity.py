"""
Playlist Similarity Demo
Task 4: Compare playlists using different methods
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.data_loader import load_playlists_from_parquet
from src.similarity.playlist_similarity import PlaylistSimilarity


def main():
    print("=" * 70)
    print("PLAYLIST SIMILARITY DEMO (Task 4)")
    print("=" * 70)
    print()

    # Load sample playlists
    print("Loading sample playlists...")
    playlists, spark = load_playlists_from_parquet(limit=10)

    if len(playlists) < 2:
        print("ERROR: Need at least 2 playlists")
        spark.stop()
        return

    # ================================================================
    # Method 1: Feature-Based Similarity
    # ================================================================
    print("METHOD 1: Feature-Based Similarity")
    print("-" * 70)
    print("Uses average pairwise track similarity")
    print()

    playlist_sim = PlaylistSimilarity(method="feature_based")

    P = playlists[0]
    Q = playlists[1]

    print(f"Playlist 1:")
    print(f"  Name: {P.get('name', 'Untitled')}")
    print(f"  Tracks: {len(P['tracks'])}")
    print(f"  Sample tracks:")
    for track in P["tracks"][:3]:
        print(f"    - {track['track_name']} by {track['artist_name']}")
    print()

    print(f"Playlist 2:")
    print(f"  Name: {Q.get('name', 'Untitled')}")
    print(f"  Tracks: {len(Q['tracks'])}")
    print(f"  Sample tracks:")
    for track in Q["tracks"][:3]:
        print(f"    - {track['track_name']} by {track['artist_name']}")
    print()

    print("Computing similarity...")
    similarity = playlist_sim.feature_based_similarity(P, Q)
    print(f"Similarity Score: {similarity:.4f}")
    print()

    if similarity > 0.6:
        interpretation = "Very similar - Similar musical tastes"
    elif similarity > 0.4:
        interpretation = "Moderately similar - Some overlap in style"
    elif similarity > 0.2:
        interpretation = "Somewhat similar - Few commonalities"
    else:
        interpretation = "Different - Distinct musical styles"

    print(f"Interpretation: {interpretation}")
    print()

    # ================================================================
    # Method 2: Track Overlap Similarity
    # ================================================================
    print("METHOD 2: Track Overlap Similarity")
    print("-" * 70)
    print("Uses Jaccard/Cosine on track sets")
    print()

    response = input("Build overlap model? (y/n): ")
    if response.lower() == "y":
        print()
        print("Loading more playlists...")
        playlists_large, _ = load_playlists_from_parquet(sample_fraction=0.05)

        playlist_sim_overlap = PlaylistSimilarity(method="overlap")
        playlist_sim_overlap.fit_overlap(playlists_large)
        print()

        # Compare using overlap
        pid1 = P["pid"]
        pid2 = Q["pid"]

        if (
            pid1 in playlist_sim_overlap.playlist_to_idx
            and pid2 in playlist_sim_overlap.playlist_to_idx
        ):
            jaccard = playlist_sim_overlap.jaccard_similarity_overlap(pid1, pid2)
            cosine = playlist_sim_overlap.cosine_similarity_overlap(pid1, pid2)
            hybrid = playlist_sim_overlap.hybrid_similarity_overlap(
                pid1, pid2, alpha=0.6
            )

            print("Comparing similarity metrics for these two playlists:")
            print(f"  Jaccard Similarity: {jaccard:.4f}")
            print(f"  Cosine Similarity: {cosine:.4f}")
            print(f"  Hybrid Similarity: {hybrid:.4f} ⭐ (0.6×cosine + 0.4×jaccard)")
            print()

            # Find similar playlists to P using different methods
            print(f"Finding playlists similar to: {P.get('name', 'Untitled')}")
            print()

            similar_jaccard = playlist_sim_overlap.find_similar_playlists_overlap(
                pid1, n=5, metric="jaccard"
            )
            similar_cosine = playlist_sim_overlap.find_similar_playlists_overlap(
                pid1, n=5, metric="cosine"
            )
            similar_hybrid = playlist_sim_overlap.find_similar_playlists_hybrid(
                pid1, n=5, alpha=0.6
            )

            print("Top 5 Similar Playlists (Jaccard):")
            for i, (pid, score, name) in enumerate(similar_jaccard, 1):
                print(f"  {i}. {name[:45]:45s} | {score:.4f}")
            print()

            print("Top 5 Similar Playlists (Cosine):")
            for i, (pid, score, name) in enumerate(similar_cosine, 1):
                print(f"  {i}. {name[:45]:45s} | {score:.4f}")
            print()

            print("Top 5 Similar Playlists (HYBRID ⭐):")
            for i, (pid, hybrid_score, jac, cos, name) in enumerate(similar_hybrid, 1):
                print(
                    f"  {i}. {name[:45]:45s} | {hybrid_score:.4f} (J:{jac:.4f} C:{cos:.4f})"
                )
            print()
            print("Note: Hybrid reduces playlist size bias!")
            print()
        else:
            print("Playlists not found in overlap model")
            print()

    # ================================================================
    # Compare Multiple Playlists
    # ================================================================
    print("COMPARING MULTIPLE PLAYLISTS")
    print("-" * 70)

    playlist_sim = PlaylistSimilarity(method="feature_based")
    reference = playlists[0]

    print(
        f"Reference: {reference.get('name', 'Untitled')} ({len(reference['tracks'])} tracks)"
    )
    print()
    print("Comparing with other playlists:")
    print()

    for i, playlist in enumerate(playlists[1:6], 1):
        sim = playlist_sim.feature_based_similarity(reference, playlist)
        print(f"{i}. {playlist.get('name', 'Untitled')[:40]:40s} | Score: {sim:.4f}")

    print()

    # Cleanup
    spark.stop()

    print("=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
