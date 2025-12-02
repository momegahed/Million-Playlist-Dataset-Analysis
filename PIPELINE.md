# Million Playlist Dataset - Data Pipeline Architecture

## Overview

This document describes the data processing pipeline for the Million Playlist Dataset, including stored artifacts, data flow, and incremental update strategies.

**📚 Related Documentation:**
- [README.md](README.md) - Main project documentation
- [QUICKSTART.md](QUICKSTART.md) - 5-minute getting started guide

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         DATA PIPELINE                                │
└─────────────────────────────────────────────────────────────────────┘

[1] RAW DATA INGESTION
    │
    ├─> Input: JSON files (~35GB, 1000 slices)
    │   Location: data/*.json
    │   Source: Kaggle / Spotify Million Playlist Dataset
    │
    └─> Artifact: None (raw data, not version controlled)

    ↓

[2] DATA TRANSFORMATION (Task 1)
    │
    ├─> Process: JSON → Parquet conversion
    │   Tool: PySpark with multiLine JSON reader
    │   Module: src/data/converter.py
    │
    └─> Artifact: Parquet files
        Location: mpd_parquet/*.parquet
        Size: ~8GB (4.4x compression)
        Schema: Enforced, optimized for analytics
        Benefits:
          • Columnar storage → Fast aggregations
          • Predicate pushdown → Skip unnecessary data
          • Compression → 4-5x size reduction
          • Schema enforcement → Data quality

    ↓

[3] STATISTICAL ANALYSIS (Task 2)
    │
    ├─> Process: Descriptive statistics & visualizations
    │   Module: src/data/statistics.py
    │   Input: mpd_parquet/*.parquet
    │
    └─> Artifacts: Statistical reports
        Location: output/*.png
        Files:
          • artist_diversity_distribution.png
          • followers_log_distribution.png
          • playlist_length_distribution.png
          • top_artists.png
          • top_tracks.png
        Metadata: In-memory statistics (JSON serializable)

    ↓

[4] SIMILARITY MODELS (Tasks 3-4)
    │
    ├─> Process A: Feature-based similarity
    │   │   Method: Metadata-based (artist, duration, album)
    │   │   Module: src/similarity/track_similarity.py
    │   │   Module: src/similarity/playlist_similarity.py
    │   │
    │   └─> Artifact: None (computed on-the-fly)
    │       Rationale: Fast computation, no storage needed
    │       Usage: Real-time similarity queries
    │
    └─> Process B: Collaborative filtering (optional)
        │   Method: Co-occurrence matrix
        │   Module: src/similarity/track_similarity.py (fit_collaborative)
        │   Module: src/similarity/playlist_similarity.py (fit_overlap)
        │
        └─> Artifact: Sparse matrices (pickled)
            Location: models/track_similarity.pkl
            Location: models/playlist_similarity.pkl
            Size: ~100-500MB (depending on sample size)
            Format: scipy.sparse.csr_matrix
            Contains:
              • Track-playlist co-occurrence matrix
              • Playlist-track membership matrix
              • Index mappings (URI ↔ matrix index)
            Benefits:
              • Pre-computed for fast lookups
              • Can be incrementally updated
              • Compressed sparse format

    ↓

[5] RECOMMENDATION ENGINE (Task 5)
    │
    ├─> Process: Playlist continuation
    │   Module: src/similarity/playlist_continuation.py
    │   Input: Similarity models (from stage 4)
    │
    └─> Artifact: Recommendation cache (optional)
        Location: cache/recommendations/*.json
        Format: {playlist_id: [recommended_tracks]}
        TTL: Configurable (e.g., 24 hours)
        Benefits:
          • Faster repeated queries
          • Can be pre-computed for popular playlists
          • Easy to invalidate on new data
```

## Stored Artifacts Summary

| Artifact | Location | Size | Update Strategy | Purpose |
|----------|----------|------|----------------|---------|
| **Raw JSON** | `data/*.json` | 35GB | Full replace | Source data |
| **Parquet Files** | `mpd_parquet/*.parquet` | ~8GB | Append/Replace | Optimized storage |
| **Statistics** | `output/*.png` | <10MB | Regenerate | Visualizations |
| **Similarity Models** | `models/*.pkl` | 100-500MB | Incremental/Retrain | Fast lookups |
| **Recommendation Cache** | `cache/*.json` | Variable | TTL-based | Performance |

## Data Flow Diagram

```
┌──────────────┐
│   Kaggle     │
│   Dataset    │
└──────┬───────┘
       │ download (src/data/downloader.py)
       ↓
┌──────────────┐
│  JSON Files  │  ←── Raw data (35GB)
│  data/*.json │
└──────┬───────┘
       │ convert (src/data/converter.py)
       ↓
┌──────────────┐
│ Parquet DB   │  ←── Optimized storage (8GB)
│mpd_parquet/  │      • Fast queries
└──────┬───────┘      • Columnar format
       │
       ├──────────────────────────────────┐
       │                                   │
       ↓                                   ↓
┌──────────────┐                  ┌──────────────┐
│ Statistics   │                  │ Similarity   │
│   Engine     │                  │   Models     │
│ (Task 2)     │                  │ (Tasks 3-4)  │
└──────┬───────┘                  └──────┬───────┘
       │                                   │
       │ generates                         │ train/load
       ↓                                   ↓
┌──────────────┐                  ┌──────────────┐
│Visualizations│                  │ Sparse       │
│ output/*.png │                  │ Matrices     │
└──────────────┘                  │ models/*.pkl │
                                  └──────┬───────┘
                                         │ use
                                         ↓
                                  ┌──────────────┐
                                  │Recommendation│
                                  │   Engine     │
                                  │  (Task 5)    │
                                  └──────────────┘
```

## Incremental Updates Strategy

### Scenario: New Playlists Arrive (Streaming/Batch)

```
New Data → data/new/*.json
           │
           ↓
     [1] Convert to Parquet
           │
           ├─> Option A: Append to existing Parquet
           │   Method: df_new.write.mode("append").parquet("mpd_parquet")
           │   Pros: Fast, preserves history
           │   Cons: File fragmentation over time
           │
           └─> Option B: Merge and rewrite
               Method: Periodic compaction (e.g., weekly)
               Pros: Optimized file structure
               Cons: More compute intensive

           ↓
     [2] Update Statistics
           │
           └─> Incremental aggregation
               • Keep running totals
               • Update top-N lists
               • Regenerate visualizations

           ↓
     [3] Update Similarity Models
           │
           ├─> Feature-based: No update needed
           │   Computed on-the-fly
           │
           └─> Collaborative: Incremental update
               For each new playlist:
                 1. Add row to sparse matrix
                 2. Update co-occurrence counts
                 3. Recompute affected similarities

               Full retrain trigger:
                 • Every N playlists (e.g., 10,000)
                 • Or weekly batch

           ↓
     [4] Invalidate Caches
           │
           └─> Clear recommendation cache
               for affected playlists
```

## Pipeline Execution Modes

### Mode 1: Full Pipeline (Initial Setup)

```bash
# Complete data processing from scratch
python src/data/downloader.py      # Download raw data
python src/data/converter.py       # JSON → Parquet
python src/data/statistics.py      # Generate stats
python examples/run_full_pipeline.py  # End-to-end demo
```

**Artifacts Created:**
- `mpd_parquet/*.parquet` (8GB)
- `output/*.png` (5 files)
- Models trained in-memory (optional save to `models/`)

### Mode 2: Incremental Update

```bash
# Process new data only
python src/data/converter.py --input data/new/*.json --mode append
python src/data/statistics.py --incremental
python src/similarity/update_models.py --new-data mpd_parquet/new/
```

**Artifacts Updated:**
- `mpd_parquet/*.parquet` (appended)
- `output/*.png` (regenerated)
- `models/*.pkl` (incrementally updated)

### Mode 3: Query/Inference Only

```bash
# Use existing artifacts, no data processing
python examples/demo_track_similarity.py
python examples/demo_continuation.py
```

**Artifacts Used:**
- `mpd_parquet/*.parquet` (read-only)
- `models/*.pkl` (if exists)

## Storage Requirements

### Development Environment (Sample Data)

```
data/               10 MB   (sample JSON files)
mpd_parquet/        5 MB    (sample Parquet)
output/             2 MB    (visualizations)
models/             0 MB    (computed on-the-fly)
─────────────────────────
Total:              ~20 MB
```

### Production Environment (Full Dataset)

```
data/               35 GB   (full JSON dataset)
mpd_parquet/        8 GB    (full Parquet)
output/             5 MB    (visualizations)
models/             500 MB  (pre-computed matrices)
cache/              100 MB  (recommendation cache)
─────────────────────────
Total:              ~44 GB
```

### Optimization Strategies

1. **Delete raw JSON after conversion**
   ```bash
   rm -rf data/*.json  # Save 35GB
   ```
   Keep only Parquet files (8GB)

2. **Use sampling for development**
   ```python
   # Load 10% of data for testing
   playlists = load_playlists_from_parquet(sample_fraction=0.10)
   ```

3. **Lazy model training**
   ```python
   # Only train collaborative models when needed
   if use_collaborative:
       model.fit_collaborative(playlists)
   ```

## Performance Characteristics

| Stage | Input Size | Output Size | Time | Memory |
|-------|-----------|-------------|------|--------|
| Download | - | 35GB | 5-10 min | Low |
| Convert | 35GB | 8GB | 2-3 min | 4-8GB |
| Statistics | 8GB | 5MB | 1-2 min | 4GB |
| Feature Similarity | - | - | <1ms/query | Low |
| Collaborative Training | 8GB | 500MB | 5-10 min | 8GB |
| Recommendations | - | - | <10ms/query | Low |

## Monitoring & Observability

### Key Metrics to Track

1. **Data Volume**
   - Number of playlists processed
   - Number of unique tracks
   - Storage used

2. **Pipeline Health**
   - Conversion success rate
   - Data quality issues
   - Failed computations

3. **Model Performance**
   - Similarity computation time
   - Recommendation accuracy
   - Cache hit rate

### Logging Strategy

```python
# Example logging in pipeline
import logging

logger = logging.getLogger(__name__)

logger.info(f"Processing {len(playlists)} playlists")
logger.debug(f"Parquet size: {parquet_size_mb}MB")
logger.warning(f"Skipped {errors} invalid records")
logger.error(f"Conversion failed: {error_msg}")
```

## Future Enhancements

1. **Real-time Streaming**
   - Apache Kafka for data ingestion
   - Spark Streaming for real-time processing
   - Continuous model updates

2. **Distributed Processing**
   - Spark cluster deployment
   - Distributed similarity computation
   - Parallel recommendation serving

3. **Advanced Models**
   - Deep learning embeddings (Word2Vec, Track2Vec)
   - Graph neural networks for playlist graphs
   - Transformer models for sequence prediction

4. **API Layer**
   - REST API for similarity queries
   - WebSocket for real-time recommendations
   - Batch API for bulk processing

## References

### External Resources
- [PySpark Structured Streaming](https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html)
- [Parquet Format Specification](https://parquet.apache.org/docs/)
- [Incremental Learning Strategies](https://en.wikipedia.org/wiki/Incremental_learning)

### Project Documentation
- [README.md](README.md) - Complete project documentation
- [QUICKSTART.md](QUICKSTART.md) - Quick start guide
- [Examples](examples/) - Demo scripts
- [Notebooks](notebooks/) - Jupyter notebooks
