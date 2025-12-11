"""
Playlist Continuation (Track Recommendation)
Task 5: Suggest the best next track for a playlist

Supports two approaches:
1. Feature-based: Average track similarity (original approach)
2. Collaborative filtering: Uses playlist similarity + sequential patterns (Kane's approach)
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union, Set
import numpy as np
from collections import defaultdict, Counter
from scipy.sparse import lil_matrix, csr_matrix as CSRMatrix
from sklearn.metrics.pairwise import cosine_similarity

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.similarity.track_similarity import TrackSimilarity


class PlaylistContinuation:
    """
    Recommend tracks to continue a playlist.

    Supports two algorithms:
    1. Feature-based: Average track similarity (original)
    2. Collaborative filtering: Playlist similarity + sequential patterns (enhanced)
    """

    def __init__(
        self, track_similarity_calculator: Optional[TrackSimilarity] = None
    ) -> None:
        """
        Initialize playlist continuation engine.

        Args:
            track_similarity_calculator: TrackSimilarity instance (for feature-based method)
        """
        self.track_sim_calc: TrackSimilarity = (
            track_similarity_calculator or TrackSimilarity("feature_based")
        )

        # For collaborative filtering
        self.playlists: List[Dict[str, Any]] = []
        self.playlist_tracks: Dict[int, Set[str]] = {}
        self.all_tracks: Set[str] = set()
        self.track_to_idx: Dict[str, int] = {}
        self.playlist_to_idx: Dict[int, int] = {}
        self.idx_to_playlist: Dict[int, int] = {}
        self.playlist_track_matrix: Optional[CSRMatrix] = None

        # Track metadata
        self.track_names: Dict[str, str] = {}
        self.artist_names: Dict[str, str] = {}
        self.album_names: Dict[str, str] = {}

        # Sequential patterns (Markov chain for track transitions)
        self.track_transitions: Dict[str, Counter] = defaultdict(Counter)
        self.track_frequencies: Counter = Counter()

    def suggest_track(
        self,
        playlist: Dict[str, Any],
        candidate_tracks: List[Dict[str, Any]],
        top_n: int = 1,
    ) -> Union[
        Tuple[Optional[Dict[str, Any]], float], List[Tuple[Dict[str, Any], float]]
    ]:
        """
        Suggest best-fitting tracks from candidates.

        Algorithm:
            For each candidate:
                score = avg(similarity(candidate, track) for track in playlist)
            Return candidate(s) with highest score

        Args:
            playlist: Playlist dictionary with key 'tracks'
            candidate_tracks: List of candidate track dictionaries
            top_n: Number of recommendations to return (default: 1)

        Returns:
            If top_n=1: Tuple of (best_track, score)
            If top_n>1: List of tuples [(track, score), ...]
        """
        if not playlist["tracks"] or not candidate_tracks:
            return (None, 0.0) if top_n == 1 else []

        # Compute score for each candidate
        scored_candidates = []

        for candidate in candidate_tracks:
            score = 0.0
            for track in playlist["tracks"]:
                score += self.track_sim_calc.feature_based_similarity(track, candidate)
            score /= len(playlist["tracks"])

            scored_candidates.append((candidate, round(score, 4)))

        # Sort by score (descending)
        scored_candidates.sort(key=lambda x: x[1], reverse=True)

        # Return top N
        if top_n == 1:
            return scored_candidates[0] if scored_candidates else (None, 0.0)
        else:
            return scored_candidates[:top_n]

    def suggest_from_pool(
        self,
        playlist: Dict[str, Any],
        track_pool: List[Dict[str, Any]],
        top_n: int = 5,
        exclude_existing: bool = True,
    ) -> List[Tuple[Dict[str, Any], float, str]]:
        """
        Suggest tracks from a large pool, with optional filtering.

        Args:
            playlist: Playlist dictionary with key 'tracks'
            track_pool: Large list of candidate tracks
            top_n: Number of recommendations to return
            exclude_existing: Whether to exclude tracks already in playlist

        Returns:
            List of tuples [(track, score, reason), ...]
        """
        if exclude_existing:
            # Get URIs of existing tracks
            existing_uris = set(track.get("track_uri") for track in playlist["tracks"])

            # Filter candidates
            candidates = [
                track
                for track in track_pool
                if track.get("track_uri") not in existing_uris
            ]
        else:
            candidates = track_pool

        # Get top recommendations
        recommendations = self.suggest_track(playlist, candidates, top_n=top_n)

        # Add reasoning
        results = []
        for track, score in recommendations:
            # Determine reason for recommendation
            if score > 0.7:
                reason = "Excellent fit - Very similar style"
            elif score > 0.5:
                reason = "Good fit - Similar characteristics"
            elif score > 0.3:
                reason = "Moderate fit - Some similarities"
            else:
                reason = "Low fit - Different style"

            results.append((track, score, reason))

        return results

    def explain_recommendation(
        self, playlist: Dict[str, Any], recommended_track: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Explain why a track was recommended.

        Args:
            playlist: Playlist dictionary
            recommended_track: Recommended track dictionary

        Returns:
            dict: Explanation details
        """
        # Find most similar track in playlist
        max_sim = 0.0
        most_similar_track = None

        for track in playlist["tracks"]:
            sim = self.track_sim_calc.feature_based_similarity(track, recommended_track)
            if sim > max_sim:
                max_sim = sim
                most_similar_track = track

        explanation = {
            "overall_score": self.suggest_track(playlist, [recommended_track], top_n=1)[
                1
            ],
            "most_similar_track": most_similar_track,
            "max_similarity": round(max_sim, 4),
            "reasons": [],
        }

        # Analyze similarity reasons
        if most_similar_track:
            if recommended_track.get("artist_name") == most_similar_track.get(
                "artist_name"
            ):
                explanation["reasons"].append(
                    f"Same artist: {recommended_track.get('artist_name')}"
                )

            if recommended_track.get("album_name") == most_similar_track.get(
                "album_name"
            ):
                explanation["reasons"].append(
                    f"Same album: {recommended_track.get('album_name')}"
                )

            duration_diff = (
                abs(
                    recommended_track.get("duration_ms", 0)
                    - most_similar_track.get("duration_ms", 0)
                )
                / 1000
            )  # Convert to seconds
            if duration_diff < 30:
                explanation["reasons"].append(
                    f"Similar duration (~{int(recommended_track.get('duration_ms', 0) / 1000)}s)"
                )

        if not explanation["reasons"]:
            explanation["reasons"].append("General musical similarity")

        return explanation

    # ================================================================
    # Collaborative Filtering Methods (Kane's approach)
    # ================================================================

    def fit_collaborative(self, playlists: List[Dict[str, Any]]) -> None:
        """
        Build collaborative filtering model from playlists.

        This method implements Kane's approach:
        - Builds playlist-track matrix for similarity computation
        - Learns sequential patterns (Markov chain for track transitions)
        - Stores track metadata for recommendations

        Args:
            playlists: List of playlist dictionaries with structure:
                {
                    'pid': playlist_id,
                    'tracks': [
                        {'track_uri': ..., 'track_name': ..., 'artist_name': ..., 'pos': ...},
                        ...
                    ]
                }
        """
        print("Building collaborative filtering model...")

        self.playlists = playlists

        # Build playlist-track mappings and sequential patterns
        for playlist in playlists:
            pid = playlist["pid"]
            tracks = []

            for track in playlist["tracks"]:
                track_uri = track["track_uri"]
                tracks.append(track_uri)
                self.all_tracks.add(track_uri)
                self.track_frequencies[track_uri] += 1

                # Store metadata
                if track_uri not in self.track_names:
                    self.track_names[track_uri] = track.get("track_name", "Unknown")
                    self.artist_names[track_uri] = track.get("artist_name", "Unknown")
                    self.album_names[track_uri] = track.get("album_name", "Unknown")

            self.playlist_tracks[pid] = set(tracks)

            # Build transition model (bigrams) for sequential patterns
            for i in range(len(tracks) - 1):
                current_track = tracks[i]
                next_track = tracks[i + 1]
                self.track_transitions[current_track][next_track] += 1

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
        print("✓ Collaborative filtering model built")

    def _jaccard_similarity(self, tracks1: Set[str], tracks2: Set[str]) -> float:
        """Compute Jaccard similarity between two track sets."""
        if len(tracks1) == 0 or len(tracks2) == 0:
            return 0.0

        intersection = len(tracks1 & tracks2)
        union = len(tracks1 | tracks2)

        return intersection / union if union > 0 else 0.0

    def _cosine_similarity_tracks(self, tracks: Set[str]) -> np.ndarray:
        """
        Compute cosine similarity between partial playlist and all playlists.
        Returns array of similarity scores.
        """
        # Create binary vector for partial playlist
        vec = np.zeros((1, len(self.all_tracks)))
        for track in tracks:
            if track in self.track_to_idx:
                track_idx = self.track_to_idx[track]
                vec[0, track_idx] = 1

        # Compute similarity with all playlists
        similarities = cosine_similarity(vec, self.playlist_track_matrix)[0]

        return similarities

    def _hybrid_similarity_tracks(
        self, partial_tracks_set: Set[str], alpha: float = 0.6
    ) -> np.ndarray:
        """
        Compute HYBRID similarity using Task 4's approach.

        Formula: hybrid = alpha × cosine + (1-alpha) × jaccard
        Default alpha=0.6 (60% cosine, 40% jaccard)
        """
        # Get cosine similarities (vectorized)
        cosine_sims = self._cosine_similarity_tracks(partial_tracks_set)

        # Compute Jaccard similarities
        jaccard_sims = np.zeros(len(self.playlist_tracks))
        for pid, tracks in self.playlist_tracks.items():
            idx = self.playlist_to_idx[pid]
            jaccard_sims[idx] = self._jaccard_similarity(partial_tracks_set, tracks)

        # Combine using weighted average (Task 4 strategy)
        hybrid_sims = alpha * cosine_sims + (1 - alpha) * jaccard_sims

        return hybrid_sims

    def find_similar_playlists_collaborative(
        self,
        partial_tracks: List[str],
        n: int = 50,
        method: str = "hybrid",
        alpha: float = 0.6,
    ) -> List[Tuple[int, float, str]]:
        """
        Find n most similar playlists to partial playlist.

        Uses HYBRID similarity method from Task 4 by default (60% cosine + 40% jaccard).

        Args:
            partial_tracks: List of track URIs
            n: Number of similar playlists to return
            method: 'hybrid' (default), 'cosine', or 'jaccard'
            alpha: Weight for cosine in hybrid mode (default 0.6)

        Returns:
            list: Tuples of (pid, similarity_score, playlist_name)
        """
        partial_tracks_set = set(partial_tracks)

        if method == "hybrid":
            # HYBRID METHOD (Task 4 strategy)
            similarities = self._hybrid_similarity_tracks(
                partial_tracks_set, alpha=alpha
            )

            # Get top N
            top_indices = np.argsort(similarities)[::-1][:n]

            results = []
            for idx in top_indices:
                pid = self.idx_to_playlist[idx]
                playlist = next((p for p in self.playlists if p["pid"] == pid), None)
                playlist_name = playlist["name"] if playlist else "Unknown"
                results.append((pid, float(similarities[idx]), playlist_name))

            return results

        elif method == "cosine":
            # Vectorized cosine similarity
            similarities = self._cosine_similarity_tracks(partial_tracks_set)

            # Get top N
            top_indices = np.argsort(similarities)[::-1][:n]

            results = []
            for idx in top_indices:
                pid = self.idx_to_playlist[idx]
                playlist = next((p for p in self.playlists if p["pid"] == pid), None)
                playlist_name = playlist["name"] if playlist else "Unknown"
                results.append((pid, float(similarities[idx]), playlist_name))

            return results

        else:  # jaccard
            similarities = []
            for pid, tracks in self.playlist_tracks.items():
                sim = self._jaccard_similarity(partial_tracks_set, tracks)
                if sim > 0:
                    playlist = next(
                        (p for p in self.playlists if p["pid"] == pid), None
                    )
                    playlist_name = playlist["name"] if playlist else "Unknown"
                    similarities.append((pid, sim, playlist_name))

            similarities.sort(key=lambda x: x[1], reverse=True)
            return similarities[:n]

    def recommend_tracks_collaborative(
        self,
        partial_playlist: Dict[str, Any],
        n_similar: int = 50,
        n_recommendations: int = 10,
        use_transitions: bool = True,
        position_weight: bool = True,
    ) -> List[Tuple[str, float, str, str, int]]:
        """
        Recommend tracks using collaborative filtering + sequential patterns.

        This implements Kane's approach:
        - Find similar playlists using HYBRID similarity (Task 4 strategy)
        - Collect candidate tracks weighted by playlist similarity
        - Add sequential pattern bonus from Markov chain
        - Return top N recommendations

        Args:
            partial_playlist: dict with 'tracks' (list of track URIs)
            n_similar: number of similar playlists to consider
            n_recommendations: number of tracks to recommend
            use_transitions: whether to use sequential patterns
            position_weight: whether to weight by track position

        Returns:
            List of (track_uri, score, track_name, artist_name, count) tuples
        """
        # Get existing tracks
        existing_tracks = set(partial_playlist["tracks"])

        # Find similar playlists using HYBRID method (Task 4 strategy)
        similar_playlists = self.find_similar_playlists_collaborative(
            partial_playlist["tracks"], n=n_similar, method="hybrid", alpha=0.6
        )

        if not similar_playlists:
            # Fallback to popular tracks
            return self._recommend_popular(existing_tracks, n_recommendations)

        # Collect candidate tracks with scores
        track_scores = defaultdict(float)
        track_counts = Counter()

        for pid, similarity, _ in similar_playlists:
            playlist = next((p for p in self.playlists if p["pid"] == pid), None)
            if not playlist:
                continue

            for track_dict in playlist["tracks"]:
                track_uri = track_dict["track_uri"]

                # Skip tracks already in partial playlist
                if track_uri in existing_tracks:
                    continue

                # Base score: weighted by playlist similarity
                score = similarity

                # Position weight: earlier tracks more important
                if position_weight:
                    position_bonus = 1.0 / (track_dict.get("pos", 0) + 1)
                    score *= position_bonus

                track_scores[track_uri] += score
                track_counts[track_uri] += 1

        # Sequential patterns bonus
        if use_transitions and len(partial_playlist["tracks"]) > 0:
            last_tracks = partial_playlist["tracks"][-3:]  # Consider last 3 tracks

            for last_track in last_tracks:
                if last_track in self.track_transitions:
                    transitions = self.track_transitions[last_track]
                    total_transitions = sum(transitions.values())

                    for track_uri, count in transitions.items():
                        if track_uri not in existing_tracks:
                            # Add transition probability as bonus
                            transition_prob = count / total_transitions
                            track_scores[track_uri] += (
                                transition_prob * 0.5
                            )  # 50% weight

        # Normalize scores
        if track_scores:
            max_score = max(track_scores.values())
            for track_uri in track_scores:
                track_scores[track_uri] /= max_score

        # Build recommendations
        recommendations = []
        for track_uri, score in track_scores.items():
            recommendations.append(
                (
                    track_uri,
                    score,
                    self.track_names.get(track_uri, "Unknown"),
                    self.artist_names.get(track_uri, "Unknown"),
                    track_counts[track_uri],
                )
            )

        # Sort by score
        recommendations.sort(key=lambda x: x[1], reverse=True)

        return recommendations[:n_recommendations]

    def _recommend_popular(
        self, existing_tracks: Set[str], n: int
    ) -> List[Tuple[str, float, str, str, int]]:
        """Fallback: recommend most popular tracks not in playlist"""
        recommendations = []

        for track_uri, count in self.track_frequencies.most_common(n * 2):
            if track_uri not in existing_tracks:
                recommendations.append(
                    (
                        track_uri,
                        count
                        / self.track_frequencies.most_common(1)[0][1],  # normalized
                        self.track_names.get(track_uri, "Unknown"),
                        self.artist_names.get(track_uri, "Unknown"),
                        count,
                    )
                )

                if len(recommendations) >= n:
                    break

        return recommendations
