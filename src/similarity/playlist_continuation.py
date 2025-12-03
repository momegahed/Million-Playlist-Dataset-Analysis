"""
Playlist Continuation (Track Recommendation)
Task 5: Suggest the best next track for a playlist
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.similarity.track_similarity import TrackSimilarity


class PlaylistContinuation:
    """
    Recommend tracks to continue a playlist.

    Algorithm: For each candidate track, compute average similarity
    with all tracks in the playlist. Recommend track with highest score.
    """

    def __init__(
        self, track_similarity_calculator: Optional[TrackSimilarity] = None
    ) -> None:
        """
        Initialize playlist continuation engine.

        Args:
            track_similarity_calculator: TrackSimilarity instance
        """
        self.track_sim_calc: TrackSimilarity = (
            track_similarity_calculator or TrackSimilarity("feature_based")
        )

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
