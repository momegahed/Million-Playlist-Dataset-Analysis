# Million Playlist Dataset - Analysis Project

**Course**: INFO-H600 Computing Foundations of Data Sciences
**Dataset**: [Spotify Million Playlist Dataset](https://www.kaggle.com/datasets/himanshuwagh/spotify-million/)
**Team**: Group P.15

## Overview

This project implements a **complete data processing pipeline** for the Million Playlist Dataset from Spotify, containing **1 million playlists** with detailed track information (~35GB JSON data).

### Pipeline Architecture

```
RAW DATA → TRANSFORMATION → ANALYSIS → SIMILARITY MODELS → RECOMMENDATIONS
(35GB JSON)   (8GB Parquet)   (Stats)   (Matrices)        (API)
```

We address five key tasks through a multi-stage pipeline:
1. **Big Dataset Handling** - Scalable ETL using PySpark
2. **Statistical Analysis** - Descriptive statistics and visualizations
3. **Track Similarity** - Computing similarity between tracks (0-1 scale)
4. **Playlist Similarity** - Measuring similarity between playlists (0-1 scale)
5. **Playlist Continuation** - Recommending tracks to extend playlists

📊 **See [PIPELINE.md](PIPELINE.md) for detailed pipeline architecture and data flow**

---

**📚 Documentation:**
- **[QUICKSTART.md](QUICKSTART.md)** - Get started in 5 minutes
- **[PIPELINE.md](PIPELINE.md)** - Detailed pipeline architecture
- **[README.md](README.md)** - Complete project documentation (this file)

---

## Quick Start

### Prerequisites

- **Python 3.9+**
- **Java 17+** (required for PySpark)
- **8GB+ RAM** recommended

### Installation

**Step 1**: Install dependencies

```bash
pip install -r requirements.txt
```

**Step 2**: Install Java 17 (if not already installed)

```bash
# macOS
brew install openjdk@17

# Set environment variables
export PATH="/opt/homebrew/opt/openjdk@17/bin:$PATH"
export JAVA_HOME="/opt/homebrew/opt/openjdk@17"
```

**Step 3**: Download and process dataset

```bash
# Download dataset from Kaggle
python src/data/downloader.py

# Convert to optimized Parquet format
python src/data/converter.py

# Generate statistical visualizations
python src/data/statistics.py
```

### Run Pipeline

**Option 1: Automated Pipeline Orchestrator** (Recommended)

```bash
# Run complete pipeline with artifact management
python pipeline_orchestrator.py --mode full

# With model training (saves pre-computed similarity matrices)
python pipeline_orchestrator.py --mode full --train-models

# Regenerate statistics only
python pipeline_orchestrator.py --mode stats-only
```

**Option 2: Manual Step-by-Step**

```bash
# Download dataset
python src/data/downloader.py

# Convert to Parquet
python src/data/converter.py

# Generate statistics
python src/data/statistics.py
```

**Option 3: Interactive Examples**

```bash
# Complete pipeline demo
python examples/run_full_pipeline.py

# Individual task demos
python examples/demo_track_similarity.py
python examples/demo_playlist_similarity.py
python examples/demo_continuation.py
```

**Option 4: Jupyter Notebooks** (Interactive Exploration)

```bash
# Launch Jupyter
jupyter notebook

# Open notebooks:
# - notebooks/01_complete_analysis.ipynb (All 5 tasks demonstration)
# - notebooks/02_statistics_visualization.ipynb (Interactive statistics with plots)
```

## Project Structure

```
INFO-H600-final-project/
├── README.md                      # This file (main documentation)
├── QUICKSTART.md                  # 5-minute getting started guide
├── PIPELINE.md                    # Pipeline architecture
├── config.py                      # Central configuration
├── requirements.txt               # Python dependencies
│
├── src/                           # Source code
│   ├── data/                      # Tasks 1-2: Data processing
│   │   ├── downloader.py          # Download from Kaggle
│   │   ├── converter.py           # JSON → Parquet conversion
│   │   └── statistics.py          # Statistical analysis
│   │
│   ├── similarity/                # Tasks 3-5: Similarity engine
│   │   ├── track_similarity.py    # Track similarity (Task 3)
│   │   ├── playlist_similarity.py # Playlist similarity (Task 4)
│   │   └── playlist_continuation.py # Recommendations (Task 5)
│   │
│   └── utils/                     # Shared utilities
│       └── data_loader.py         # Data loading helpers
│
├── examples/                      # Runnable demos
│   ├── run_full_pipeline.py       # Complete workflow
│   ├── demo_track_similarity.py
│   ├── demo_playlist_similarity.py
│   └── demo_continuation.py
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_complete_analysis.ipynb # All 5 tasks demo
│   └── 02_statistics_visualization.ipynb # Interactive statistics
│
├── pipeline_orchestrator.py      # Pipeline automation script
│
├── data/                          # Raw JSON data (gitignored)
├── mpd_parquet/                   # Processed Parquet files (gitignored)
├── models/                        # Trained models (gitignored)
├── cache/                         # Recommendation cache (gitignored)
├── output/                        # Generated visualizations
│
└── PIPELINE.md                    # Pipeline architecture documentation
```

## Task Implementations

### Task 1: Big Dataset Handling

**Challenge**: Process 35GB of nested JSON data efficiently

**Solution**:
- **PySpark** for distributed processing
- **Parquet format** for columnar storage (4-5x compression)
- **Memory optimization** via batch size tuning
- **Lazy evaluation** to avoid loading entire dataset

**Files**: `src/data/converter.py`

### Task 2: Statistical Analysis

**Implemented**: `src/data/statistics.py`

**Visualizations Generated**:
1. Artist Diversity Distribution
2. Follower Distribution (log-scale)
3. Playlist Length Distribution
4. Top 10 Artists
5. Top 10 Tracks

**Output**: Saved to `output/` directory as PNG files

### Task 3: Track Similarity

**Definition**: Similarity score ∈ [0, 1] where 1 = identical tracks

**Two Approaches**:

#### Approach 1: Feature-Based (Default)

```python
from src.similarity.track_similarity import TrackSimilarity

track_sim = TrackSimilarity(method='feature_based')
similarity = track_sim.feature_based_similarity(track1, track2)
```

**Formula**:
```
similarity = 0.45 × artist_match
           + 0.35 × duration_similarity
           + 0.20 × album_match
```

**Advantages**:
- Simple and explainable
- Works on any pair of tracks
- No training required
- Fast computation

#### Approach 2: Collaborative Filtering

```python
track_sim = TrackSimilarity(method='collaborative')
track_sim.fit_collaborative(playlists)

# Individual metrics
jaccard = track_sim.jaccard_similarity(uri1, uri2)
cosine = track_sim.cosine_similarity_collaborative(uri1, uri2)

# Hybrid (recommended) - combines both metrics
hybrid = track_sim.hybrid_similarity(uri1, uri2, alpha=0.6)
```

**Method**: Uses playlist co-occurrence patterns (tracks that appear together are similar)

**Three Similarity Metrics**:
1. **Jaccard** - Absolute co-occurrence: `|P1 ∩ P2| / |P1 ∪ P2|`
2. **Cosine** - Relative co-occurrence (normalized)
3. **Hybrid** ⭐ - Best of both: `0.6×cosine + 0.4×jaccard`

**Advantages**:
- Leverages user behavior
- Captures implicit musical similarity
- Handles sparse data efficiently
- Hybrid method reduces popularity bias

**Files**: `src/similarity/track_similarity.py`

![Task 3 Method Diagram](docs/method_diagrams/task3_method_diagram.png)

### Task 4: Playlist Similarity

**Definition**: Similarity score ∈ [0, 1] between two playlists

**Two Approaches**:

#### Approach 1: Feature-Based (Default)

```python
from src.similarity.playlist_similarity import PlaylistSimilarity

playlist_sim = PlaylistSimilarity(method='feature_based')
similarity = playlist_sim.feature_based_similarity(playlist1, playlist2)
```

**Method**: Average pairwise track similarity

**Advantages**:
- Considers musical content, not just exact matches
- Robust to playlist variations
- Interpretable results

#### Approach 2: Track Overlap

```python
playlist_sim = PlaylistSimilarity(method='overlap')
playlist_sim.fit_overlap(playlists)

# Individual metrics
jaccard = playlist_sim.jaccard_similarity_overlap(pid1, pid2)
cosine = playlist_sim.cosine_similarity_overlap(pid1, pid2)

# Hybrid (recommended) - combines both metrics
hybrid = playlist_sim.hybrid_similarity_overlap(pid1, pid2, alpha=0.6)
```

**Method**: Jaccard or Cosine similarity on track sets

**Three Similarity Metrics**:
1. **Jaccard** - Absolute track overlap: `|T1 ∩ T2| / |T1 ∪ T2|`
2. **Cosine** - Relative overlap (less biased by size)
3. **Hybrid** ⭐ - `0.6×cosine + 0.4×jaccard`

**Advantages**:
- Fast computation with sparse matrices
- Good for finding near-duplicate playlists
- Scales well to large datasets
- Hybrid method reduces playlist size bias

**Files**: `src/similarity/playlist_similarity.py`

![Task 4 Method Diagram](docs/method_diagrams/task4_method_diagram.png)

### Task 5: Playlist Continuation

**Objective**: Recommend next track given existing playlist

**Two Approaches**:

#### Approach 1: Feature-Based (Default)

**Algorithm**:
1. For each candidate track, compute average similarity with playlist tracks
2. Return candidate with highest average similarity

```python
from src.similarity.playlist_continuation import PlaylistContinuation

continuation = PlaylistContinuation()
best_track, score = continuation.suggest_track(playlist, candidates)
```

**Features**:
- Single or multiple recommendations
- Filtering to exclude existing tracks
- Explanation of why tracks were recommended

#### Approach 2: Collaborative Filtering (Enhanced)

**Algorithm**:
1. Find similar playlists using **hybrid similarity** (Task 4 strategy)
2. Collect candidate tracks weighted by playlist similarity
3. Add sequential pattern bonus (Markov chain for track transitions)
4. Return top N recommendations

```python
continuation = PlaylistContinuation()
continuation.fit_collaborative(playlists)  # Train model

# Recommend tracks with collaborative filtering
recommendations = continuation.recommend_tracks_collaborative(
    partial_playlist={'tracks': [uri1, uri2, ...]},
    n_similar=50,
    n_recommendations=10,
    use_transitions=True  # Use Markov chain
)
```

**Advanced Features**:
- Uses hybrid similarity from Task 4 (60% cosine + 40% jaccard)
- Sequential patterns: learns which tracks follow which
- Position weighting: earlier tracks in playlists weighted more
- Fallback to popular tracks when no similar playlists found

**Files**: `src/similarity/playlist_continuation.py`

![Task 5 Method Diagram](docs/method_diagrams/task5_method_diagram.png)

## Technical Details

### Why Parquet Over JSON?

| Aspect | JSON | Parquet |
|--------|------|---------|
| Storage | 35GB | ~8GB (4.4x compression) |
| Read Speed | Slow | Fast (columnar, skip columns) |
| Query | Full scan | Predicate pushdown |
| Schema | Flexible | Enforced |

### Memory Configuration

Configured in `config.py`:
```python
SPARK_CONFIG = {
    "spark.driver.memory": "8g",
    "spark.sql.parquet.columnarReaderBatchSize": "512",
    ...
}
```

### Similarity Method Comparison

| Feature | Feature-Based | Collaborative | Overlap |
|---------|---------------|---------------|---------|
| **Data Required** | Track metadata | Playlist data | Track URIs |
| **Training** | No | Yes | Yes |
| **Speed** | Fast | Medium | Fast |
| **Cold Start** | Excellent | Poor | Poor |
| **Accuracy** | Good | Excellent | Good |

## Usage Examples

### Example 1: Track Similarity

```python
from src.similarity.track_similarity import TrackSimilarity

track_sim = TrackSimilarity(method='feature_based')

track1 = {
    'artist_name': 'Radiohead',
    'duration_ms': 240000,
    'album_name': 'OK Computer',
    'track_name': 'Paranoid Android'
}

track2 = {
    'artist_name': 'Radiohead',
    'duration_ms': 250000,
    'album_name': 'OK Computer',
    'track_name': 'Karma Police'
}

similarity = track_sim.feature_based_similarity(track1, track2)
print(f"Similarity: {similarity:.4f}")  # Output: ~0.98
```

### Example 2: Playlist Continuation

```python
from src.utils.data_loader import load_sample_playlists
from src.similarity.playlist_continuation import PlaylistContinuation

# Load data
playlists = load_sample_playlists(n=10)

# Create continuation engine
continuation = PlaylistContinuation()

# Get recommendation
input_playlist = playlists[0]
candidates = playlists[1]['tracks']

best_track, score = continuation.suggest_track(input_playlist, candidates)
print(f"Recommended: {best_track['track_name']} (score: {score:.4f})")

# Get explanation
explanation = continuation.explain_recommendation(input_playlist, best_track)
print(f"Reasons: {explanation['reasons']}")
```

### Example 3: Statistical Analysis

```python
from src.data.statistics import generate_statistics

# Generate all statistics and visualizations
stats = generate_statistics()

# Access computed statistics
print(f"Avg unique artists per playlist: {stats['artist_diversity']['mean']:.2f}")
print(f"Top artist: {stats['top_artists'][0]['artist_name']}")
```

## Configuration

Edit `config.py` to customize:

```python
# Data paths
MANUAL_DATA_PATH = "/path/to/your/data"  # Override auto-detection

# Similarity weights
FEATURE_WEIGHTS = {
    "artist": 0.45,    # Increase for more artist focus
    "duration": 0.35,
    "album": 0.20
}

# Spark configuration
SPARK_CONFIG = {
    "spark.driver.memory": "8g",  # Adjust based on your RAM
    ...
}
```

## Troubleshooting

### OutOfMemoryError

Reduce batch size in `config.py`:
```python
SPARK_CONFIG["spark.sql.parquet.columnarReaderBatchSize"] = "256"
```

### Java Not Found

Ensure Java 17 is in PATH:
```bash
which java  # Should point to Java 17
java -version  # Should show 17.x
```

### Dataset Download Fails

Check Kaggle authentication or download manually from:
https://www.kaggle.com/datasets/himanshuwagh/spotify-million/

## Development

### Adding New Similarity Algorithms

1. Extend `TrackSimilarity` or `PlaylistSimilarity` classes
2. Add new method in the class
3. Update `compute_similarity()` to support new method
4. Update `config.py` with any new parameters

### Running Tests

```bash
# TODO: Add unit tests
pytest tests/
```

## References

- [Spotify Million Playlist Dataset Challenge](https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge)
- [PySpark Documentation](https://spark.apache.org/docs/latest/api/python/)
- [Apache Parquet](https://parquet.apache.org/)
- [Collaborative Filtering](https://en.wikipedia.org/wiki/Collaborative_filtering)
