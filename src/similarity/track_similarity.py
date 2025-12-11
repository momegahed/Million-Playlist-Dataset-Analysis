"""
Track Similarity Computation
Task 3: Implement track similarity with multiple algorithms

Supports two approaches:
1. Feature-based: Uses track metadata (artist, duration, album)
2. Collaborative: Uses co-occurrence patterns in playlists
"""

import os
import sys
from typing import Dict, List, Tuple, Set, Optional, Any
import numpy as np
from numpy.typing import NDArray
from collections import defaultdict
from scipy.sparse import coo_matrix, csr_matrix, csr_matrix as CSRMatrix
from sklearn.metrics.pairwise import cosine_similarity

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import config


class TrackSimilarity:
    """
    Unified track similarity computation with multiple algorithms.
    """

    def __init__(self, method: str = "feature_based") -> None:
        """
        Initialize track similarity calculator.

        Args:
            method: Algorithm to use
                - 'feature_based': Metadata-based similarity (default)
                - 'collaborative': Co-occurrence based similarity
        """
        self.method: str = method
        self.track_data: Dict[str, Dict[str, Any]] = {}  # Store track metadata

        # For collaborative filtering
        self.track_to_playlists: Dict[str, Set[int]] = defaultdict(set)
        self.track_to_idx: Dict[str, int] = {}
        self.idx_to_track: Dict[int, str] = {}
        self.track_playlist_matrix: Optional[CSRMatrix] = None

    # ================================================================
    # Feature-Based Similarity (Ricou's approach)
    # ================================================================

    @staticmethod
    def _normalize_diff(a: float, b: float, max_range: float) -> float:
        """Normalize difference between two values to [0, 1]"""
        diff = abs(a - b)
        score = 1 - (diff / max_range)
        return max(0, min(1, score))

    def feature_based_similarity(
        self, track1: Dict[str, Any], track2: Dict[str, Any]
    ) -> float:
        """
        Compute similarity using track features (metadata).

        Formula:
            similarity = w_artist × artist_match
                       + w_duration × duration_similarity
                       + w_album × album_match

        Args:
            track1, track2: Track dictionaries with keys:
                - artist_name: Artist name
                - duration_ms: Duration in milliseconds
                - album_name: Album name (optional)

        Returns:
            float: Similarity score between 0 and 1
        """
        weights = config.FEATURE_WEIGHTS

        # 1. Artist similarity (binary: same artist = 1, different = 0)
        artist_sim = (
            1.0 if track1.get("artist_name") == track2.get("artist_name") else 0.0
        )

        # 2. Duration similarity (normalized by max difference)
        duration_sim = self._normalize_diff(
            track1.get("duration_ms", 0),
            track2.get("duration_ms", 0),
            config.MAX_DURATION_DIFF,
        )

        # 3. Album similarity (binary: same album = 1, different = 0)
        album1 = track1.get("album_name")
        album2 = track2.get("album_name")
        album_sim = 1.0 if (album1 and album2 and album1 == album2) else 0.0

        # Weighted combination
        score = (
            weights["artist"] * artist_sim
            + weights["duration"] * duration_sim
            + weights["album"] * album_sim
        )

        return round(score, 4)

    # ================================================================
    # Collaborative Filtering Similarity (Kane's approach)
    # ================================================================

    def fit_collaborative(self, playlists: List[Dict[str, Any]]) -> None:
        """
        Build co-occurrence model from playlists.

        Args:
            playlists: List of playlist dictionaries with structure:
                {
                    'pid': playlist_id,
                    'tracks': [
                        {'track_uri': ..., 'track_name': ..., 'artist_name': ...},
                        ...
                    ]
                }
        """
        print("Building track co-occurrence model...")

        # Build track-playlist mapping
        for playlist in playlists:
            pid = playlist["pid"]
            for track in playlist["tracks"]:
                track_uri = track["track_uri"]
                self.track_to_playlists[track_uri].add(pid)

                # Store track metadata
                if track_uri not in self.track_data:
                    self.track_data[track_uri] = {
                        "track_name": track.get("track_name", "Unknown"),
                        "artist_name": track.get("artist_name", "Unknown"),
                        "album_name": track.get("album_name", "Unknown"),
                    }

        # Create track index
        for idx, track_uri in enumerate(self.track_to_playlists.keys()):
            self.track_to_idx[track_uri] = idx
            self.idx_to_track[idx] = track_uri

        print(f"  Total unique tracks: {len(self.track_to_idx):,}")
        print(f"  Total playlists: {len(playlists):,}")

        # Build sparse matrix (tracks × playlists)
        num_tracks = len(self.track_to_idx)
        num_playlists = max(p["pid"] for p in playlists) + 1

        rows, cols = [], []
        for playlist in playlists:
            pid = playlist["pid"]
            for track in playlist["tracks"]:
                track_uri = track["track_uri"]
                if track_uri in self.track_to_idx:
                    track_idx = self.track_to_idx[track_uri]
                    rows.append(track_idx)
                    cols.append(pid)

        # Create sparse matrix
        data = np.ones(len(rows), dtype=np.int8)
        self.track_playlist_matrix = coo_matrix(
            (data, (rows, cols)), shape=(num_tracks, num_playlists), dtype=np.int8
        ).tocsr()

        print(
            f"  Matrix size: {self.track_playlist_matrix.data.nbytes / (1024**2):.1f} MB"
        )
        print("✓ Model built")

    def jaccard_similarity(self, track_uri1: str, track_uri2: str) -> float:
        """
        Compute Jaccard similarity based on playlist co-occurrence.

        Formula: |P1 ∩ P2| / |P1 ∪ P2|
        where P1, P2 are sets of playlists containing each track

        Args:
            track_uri1, track_uri2: Track URIs

        Returns:
            float: Jaccard similarity score between 0 and 1
        """
        if (
            track_uri1 not in self.track_to_playlists
            or track_uri2 not in self.track_to_playlists
        ):
            return 0.0

        if track_uri1 == track_uri2:
            return 1.0

        playlists1 = self.track_to_playlists[track_uri1]
        playlists2 = self.track_to_playlists[track_uri2]

        intersection = len(playlists1 & playlists2)
        union = len(playlists1 | playlists2)

        return round(intersection / union, 4) if union > 0 else 0.0

    def cosine_similarity_collaborative(
        self, track_uri1: str, track_uri2: str
    ) -> float:
        """
        Compute cosine similarity based on playlist vectors.

        Args:
            track_uri1, track_uri2: Track URIs

        Returns:
            float: Cosine similarity score between 0 and 1
        """
        if track_uri1 not in self.track_to_idx or track_uri2 not in self.track_to_idx:
            return 0.0

        if track_uri1 == track_uri2:
            return 1.0

        idx1 = self.track_to_idx[track_uri1]
        idx2 = self.track_to_idx[track_uri2]

        vec1 = self.track_playlist_matrix[idx1].toarray()
        vec2 = self.track_playlist_matrix[idx2].toarray()

        similarity = cosine_similarity(vec1, vec2)[0, 0]
        return round(float(similarity), 4)

    def hybrid_similarity(
        self, track_uri1: str, track_uri2: str, alpha: float = 0.6
    ) -> float:
        """
        Compute hybrid similarity combining Jaccard and Cosine.

        The hybrid approach combines the complementary strengths:
        - Jaccard captures absolute co-occurrence
        - Cosine captures relative co-occurrence (less biased by popularity)

        Formula: hybrid = alpha × cosine + (1-alpha) × jaccard

        Args:
            track_uri1: First track URI
            track_uri2: Second track URI
            alpha: Weight for cosine similarity (0-1). Default 0.6.

        Returns:
            float: Hybrid similarity score [0, 1]

        Recommended alpha values:
            - 0.3: Favor Jaccard (absolute co-occurrence)
            - 0.6: Balanced (recommended default)
            - 0.8: Favor Cosine (relative co-occurrence, niche discovery)
        """
        jaccard = self.jaccard_similarity(track_uri1, track_uri2)
        cosine = self.cosine_similarity_collaborative(track_uri1, track_uri2)

        # Weighted combination
        hybrid = alpha * cosine + (1 - alpha) * jaccard

        return round(float(hybrid), 4)

    def find_similar_tracks_collaborative(
        self, track_uri: str, n: int = 10, metric: str = "cosine"
    ) -> List[Tuple[str, float, str, str]]:
        """
        Find most similar tracks using collaborative filtering.

        Args:
            track_uri: Target track URI
            n: Number of similar tracks to return
            metric: Similarity metric ('cosine' or 'jaccard')

        Returns:
            list: List of tuples (track_uri, similarity_score, track_name, artist_name)
        """
        if track_uri not in self.track_to_idx:
            return []

        track_idx = self.track_to_idx[track_uri]

        if metric == "cosine":
            # Vectorized cosine similarity
            track_vec = self.track_playlist_matrix[track_idx]
            similarities_vec = cosine_similarity(track_vec, self.track_playlist_matrix)[
                0
            ]

            # Get top N (excluding itself)
            top_indices = np.argsort(similarities_vec)[::-1][1 : n + 1]

            results = []
            for idx in top_indices:
                other_uri = self.idx_to_track[idx]
                results.append(
                    (
                        other_uri,
                        round(float(similarities_vec[idx]), 4),
                        self.track_data.get(other_uri, {}).get("track_name", "Unknown"),
                        self.track_data.get(other_uri, {}).get(
                            "artist_name", "Unknown"
                        ),
                    )
                )
            return results

        else:  # jaccard
            # Compute Jaccard for all tracks
            similarities = []
            for other_uri in self.track_to_playlists.keys():
                if other_uri != track_uri:
                    sim = self.jaccard_similarity(track_uri, other_uri)
                    if sim > 0:
                        similarities.append(
                            (
                                other_uri,
                                sim,
                                self.track_data.get(other_uri, {}).get(
                                    "track_name", "Unknown"
                                ),
                                self.track_data.get(other_uri, {}).get(
                                    "artist_name", "Unknown"
                                ),
                            )
                        )

            similarities.sort(key=lambda x: x[1], reverse=True)
            return similarities[:n]

    def find_similar_tracks_hybrid(
        self, track_uri: str, n: int = 20, alpha: float = 0.6
    ) -> List[Tuple[str, float, float, float, str, str]]:
        """
        Find n most similar tracks using HYBRID similarity (Jaccard + Cosine).

        This method combines the strengths of both Jaccard and Cosine:
        - Jaccard captures absolute co-occurrence
        - Cosine captures relative co-occurrence (less biased by popularity)

        Args:
            track_uri: Track URI to find similar tracks for
            n: Number of similar tracks to return
            alpha: Weight for cosine (default 0.6 = 60% cosine, 40% jaccard)

        Returns:
            list: Tuples of (uri, hybrid_score, jaccard_score, cosine_score, track_name, artist_name)
        """
        if track_uri not in self.track_to_idx:
            return []

        # Get candidates from both methods (cast to 2*n for better coverage)
        jaccard_results = self.find_similar_tracks_collaborative(
            track_uri, n=n * 2, metric="jaccard"
        )
        cosine_results = self.find_similar_tracks_collaborative(
            track_uri, n=n * 2, metric="cosine"
        )

        # Combine all unique candidates
        all_candidates = set()
        for uri, _, _, _ in jaccard_results:
            all_candidates.add(uri)
        for uri, _, _, _ in cosine_results:
            all_candidates.add(uri)

        # Compute hybrid score for each candidate
        hybrid_scores = []
        for candidate_uri in all_candidates:
            jaccard_score = self.jaccard_similarity(track_uri, candidate_uri)
            cosine_score = self.cosine_similarity_collaborative(
                track_uri, candidate_uri
            )
            hybrid_score = alpha * cosine_score + (1 - alpha) * jaccard_score

            hybrid_scores.append(
                (
                    candidate_uri,
                    hybrid_score,
                    jaccard_score,
                    cosine_score,
                    self.track_data.get(candidate_uri, {}).get("track_name", "Unknown"),
                    self.track_data.get(candidate_uri, {}).get(
                        "artist_name", "Unknown"
                    ),
                )
            )

        # Sort by hybrid score and return top N
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        return hybrid_scores[:n]

    # ================================================================
    # Unified Interface
    # ================================================================

    def compute_similarity(self, track1: Any, track2: Any) -> float:
        """
        Compute similarity between two tracks using the configured method.

        Args:
            track1, track2: Track dictionaries or URIs (depending on method)

        Returns:
            float: Similarity score between 0 and 1
        """
        if self.method == "feature_based":
            return self.feature_based_similarity(track1, track2)
        elif self.method == "collaborative":
            # Assumes track1, track2 are URIs
            return self.cosine_similarity_collaborative(track1, track2)
        else:
            raise ValueError(f"Unknown method: {self.method}")
