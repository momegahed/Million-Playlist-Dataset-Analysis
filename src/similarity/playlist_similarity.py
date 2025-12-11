"""
Playlist Similarity Computation
Task 4: Measure similarity between playlists

Supports two approaches:
1. Feature-based: Average pairwise track similarity
2. Track overlap: Jaccard/Cosine on track sets
"""

import os
import sys
from typing import Dict, List, Tuple, Set, Optional, Any
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix as CSRMatrix
from sklearn.metrics.pairwise import cosine_similarity

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import config
from src.similarity.track_similarity import TrackSimilarity


class PlaylistSimilarity:
    """
    Unified playlist similarity computation.
    """

    def __init__(
        self,
        method: str = "feature_based",
        track_similarity_calculator: Optional[TrackSimilarity] = None,
    ) -> None:
        """
        Initialize playlist similarity calculator.

        Args:
            method: Algorithm to use
                - 'feature_based': Uses track-level feature similarity
                - 'overlap': Uses track overlap (Jaccard/Cosine)
            track_similarity_calculator: TrackSimilarity instance (for feature_based method)
        """
        self.method: str = method
        self.track_sim_calc: TrackSimilarity = (
            track_similarity_calculator or TrackSimilarity("feature_based")
        )

        # For overlap method
        self.playlists: List[Dict[str, Any]] = []
        self.playlist_tracks: Dict[int, Set[str]] = {}  # pid -> set of track URIs
        self.all_tracks: Set[str] = set()
        self.track_to_idx: Dict[str, int] = {}
        self.playlist_to_idx: Dict[int, int] = {}
        self.idx_to_playlist: Dict[int, int] = {}
        self.playlist_track_matrix: Optional[CSRMatrix] = None

    # ================================================================
    # Feature-Based Similarity
    # ================================================================

    def feature_based_similarity(
        self, playlist1: Dict[str, Any], playlist2: Dict[str, Any]
    ) -> float:
        """
        Compute similarity using average pairwise track similarity.

        This approach considers the musical content of tracks, not just
        whether playlists share exact tracks.

        Args:
            playlist1, playlist2: Playlist dictionaries with key 'tracks'

        Returns:
            float: Similarity score between 0 and 1
        """
        if not playlist1["tracks"] or not playlist2["tracks"]:
            return 0.0

        similarities = []
        for t1 in playlist1["tracks"]:
            for t2 in playlist2["tracks"]:
                sim = self.track_sim_calc.feature_based_similarity(t1, t2)
                similarities.append(sim)

        return round(sum(similarities) / len(similarities), 4) if similarities else 0.0

    # ================================================================
    # Track Overlap Similarity
    # ================================================================

    def fit_overlap(self, playlists: List[Dict[str, Any]]) -> None:
        """
        Build track overlap model from playlists.

        Args:
            playlists: List of playlist dictionaries
        """
        print("Building playlist-track overlap model...")

        self.playlists = playlists

        # Build playlist-track mapping
        for playlist in playlists:
            pid = playlist["pid"]
            tracks = set(track["track_uri"] for track in playlist["tracks"])
            self.playlist_tracks[pid] = tracks
            self.all_tracks.update(tracks)

        print(f"  Total playlists: {len(self.playlist_tracks):,}")
        print(f"  Total unique tracks: {len(self.all_tracks):,}")

        # Create indices
        self.track_to_idx = {track: idx for idx, track in enumerate(self.all_tracks)}
        self.playlist_to_idx = {
            pid: idx for idx, pid in enumerate(self.playlist_tracks.keys())
        }
        self.idx_to_playlist = {idx: pid for pid, idx in self.playlist_to_idx.items()}

        # Build sparse matrix (playlists × tracks)
        num_playlists = len(self.playlist_tracks)
        num_tracks = len(self.all_tracks)

        print(f"  Building sparse matrix ({num_playlists:,} × {num_tracks:,})...")

        self.playlist_track_matrix = lil_matrix(
            (num_playlists, num_tracks), dtype=np.int8
        )

        for pid, tracks in self.playlist_tracks.items():
            playlist_idx = self.playlist_to_idx[pid]
            for track in tracks:
                track_idx = self.track_to_idx[track]
                self.playlist_track_matrix[playlist_idx, track_idx] = 1

        # Convert to CSR for fast operations
        self.playlist_track_matrix = self.playlist_track_matrix.tocsr()

        print(
            f"  Matrix size: {self.playlist_track_matrix.data.nbytes / (1024**2):.1f} MB"
        )
        print("✓ Model built")

    def jaccard_similarity_overlap(self, pid1: int, pid2: int) -> float:
        """
        Compute Jaccard similarity based on track overlap.

        Formula: |tracks1 ∩ tracks2| / |tracks1 ∪ tracks2|

        Args:
            pid1, pid2: Playlist IDs

        Returns:
            float: Jaccard similarity between 0 and 1
        """
        if pid1 not in self.playlist_tracks or pid2 not in self.playlist_tracks:
            return 0.0

        if pid1 == pid2:
            return 1.0

        tracks1 = self.playlist_tracks[pid1]
        tracks2 = self.playlist_tracks[pid2]

        intersection = len(tracks1 & tracks2)
        union = len(tracks1 | tracks2)

        return round(intersection / union, 4) if union > 0 else 0.0

    def cosine_similarity_overlap(self, pid1: int, pid2: int) -> float:
        """
        Compute cosine similarity based on track vectors.

        Args:
            pid1, pid2: Playlist IDs

        Returns:
            float: Cosine similarity between 0 and 1
        """
        if pid1 not in self.playlist_to_idx or pid2 not in self.playlist_to_idx:
            return 0.0

        if pid1 == pid2:
            return 1.0

        idx1 = self.playlist_to_idx[pid1]
        idx2 = self.playlist_to_idx[pid2]

        vec1 = self.playlist_track_matrix[idx1].toarray()
        vec2 = self.playlist_track_matrix[idx2].toarray()

        similarity = cosine_similarity(vec1, vec2)[0, 0]
        return round(float(similarity), 4)

    def hybrid_similarity_overlap(
        self, pid1: int, pid2: int, alpha: float = 0.6
    ) -> float:
        """
        Compute hybrid similarity combining Jaccard and Cosine.

        The hybrid approach combines the complementary strengths:
        - Jaccard captures absolute track overlap
        - Cosine captures relative overlap (less biased by playlist size)

        Formula: hybrid = alpha × cosine + (1-alpha) × jaccard

        Args:
            pid1: First playlist ID
            pid2: Second playlist ID
            alpha: Weight for cosine similarity (0-1). Default 0.6.

        Returns:
            float: Hybrid similarity score [0, 1]

        Recommended alpha values:
            - 0.3: Favor Jaccard (absolute track overlap)
            - 0.6: Balanced (recommended default)
            - 0.8: Favor Cosine (relative overlap, size normalization)
        """
        jaccard = self.jaccard_similarity_overlap(pid1, pid2)
        cosine = self.cosine_similarity_overlap(pid1, pid2)

        # Weighted combination
        hybrid = alpha * cosine + (1 - alpha) * jaccard

        return round(float(hybrid), 4)

    def find_similar_playlists_overlap(
        self, pid: int, n: int = 10, metric: str = "cosine"
    ) -> List[Tuple[int, float, str]]:
        """
        Find most similar playlists using track overlap.

        Args:
            pid: Target playlist ID
            n: Number of similar playlists to return
            metric: Similarity metric ('cosine' or 'jaccard')

        Returns:
            list: List of tuples (playlist_id, similarity_score, playlist_name)
        """
        if pid not in self.playlist_to_idx:
            return []

        playlist_idx = self.playlist_to_idx[pid]

        if metric == "cosine":
            # Vectorized cosine similarity
            playlist_vec = self.playlist_track_matrix[playlist_idx]
            similarities_vec = cosine_similarity(
                playlist_vec, self.playlist_track_matrix
            )[0]

            # Get top N (excluding itself)
            top_indices = np.argsort(similarities_vec)[::-1][1 : n + 1]

            results = []
            for idx in top_indices:
                other_pid = self.idx_to_playlist[idx]
                playlist_name = next(
                    (p["name"] for p in self.playlists if p["pid"] == other_pid),
                    "Unknown",
                )
                results.append(
                    (other_pid, round(float(similarities_vec[idx]), 4), playlist_name)
                )
            return results

        else:  # jaccard
            # Compute Jaccard for all playlists
            similarities = []
            for other_pid in self.playlist_tracks.keys():
                if other_pid != pid:
                    sim = self.jaccard_similarity_overlap(pid, other_pid)
                    if sim > 0:
                        playlist_name = next(
                            (
                                p["name"]
                                for p in self.playlists
                                if p["pid"] == other_pid
                            ),
                            "Unknown",
                        )
                        similarities.append((other_pid, sim, playlist_name))

            similarities.sort(key=lambda x: x[1], reverse=True)
            return similarities[:n]

    def find_similar_playlists_hybrid(
        self, pid: int, n: int = 15, alpha: float = 0.6
    ) -> List[Tuple[int, float, float, float, str]]:
        """
        Find n most similar playlists using HYBRID similarity (Jaccard + Cosine).

        This method combines the strengths of both Jaccard and Cosine:
        - Jaccard captures absolute track overlap
        - Cosine captures relative overlap (less biased by playlist size)

        Args:
            pid: Playlist ID to find similar playlists for
            n: Number of similar playlists to return
            alpha: Weight for cosine (default 0.6 = 60% cosine, 40% jaccard)

        Returns:
            list: Tuples of (pid, hybrid_score, jaccard_score, cosine_score, playlist_name)
        """
        if pid not in self.playlist_to_idx:
            return []

        # Get candidates from both methods (cast to 2*n for better coverage)
        jaccard_results = self.find_similar_playlists_overlap(
            pid, n=n * 2, metric="jaccard"
        )
        cosine_results = self.find_similar_playlists_overlap(
            pid, n=n * 2, metric="cosine"
        )

        # Combine all unique candidates
        all_candidates = set()
        for other_pid, _, _ in jaccard_results:
            all_candidates.add(other_pid)
        for other_pid, _, _ in cosine_results:
            all_candidates.add(other_pid)

        # Compute hybrid score for each candidate
        hybrid_scores = []
        for candidate_pid in all_candidates:
            jaccard_score = self.jaccard_similarity_overlap(pid, candidate_pid)
            cosine_score = self.cosine_similarity_overlap(pid, candidate_pid)
            hybrid_score = alpha * cosine_score + (1 - alpha) * jaccard_score

            playlist_name = next(
                (p["name"] for p in self.playlists if p["pid"] == candidate_pid),
                "Unknown",
            )

            hybrid_scores.append(
                (
                    candidate_pid,
                    hybrid_score,
                    jaccard_score,
                    cosine_score,
                    playlist_name,
                )
            )

        # Sort by hybrid score and return top N
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        return hybrid_scores[:n]

    # ================================================================
    # Unified Interface
    # ================================================================

    def compute_similarity(self, playlist1: Any, playlist2: Any) -> float:
        """
        Compute similarity between two playlists using configured method.

        Args:
            playlist1, playlist2: Playlist dictionaries or IDs (depending on method)

        Returns:
            float: Similarity score between 0 and 1
        """
        if self.method == "feature_based":
            return self.feature_based_similarity(playlist1, playlist2)
        elif self.method == "overlap":
            # Assumes playlist1, playlist2 are PIDs
            return self.cosine_similarity_overlap(playlist1, playlist2)
        else:
            raise ValueError(f"Unknown method: {self.method}")
