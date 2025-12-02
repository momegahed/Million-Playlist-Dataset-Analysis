# Quick Start Guide

**📚 Related Documentation:**
- [README.md](README.md) - Complete project documentation
- [PIPELINE.md](PIPELINE.md) - Data pipeline architecture

---

## 🚀 Getting Started in 5 Minutes

### Option 1: Automated Pipeline (Easiest)

```bash
# Install dependencies
pip install -r requirements.txt

# Run complete pipeline
python pipeline_orchestrator.py --mode full

# That's it! The pipeline will:
# ✓ Download data (if needed)
# ✓ Convert to Parquet
# ✓ Generate statistics
# ✓ Create visualizations in output/
```

### Option 2: Step-by-Step

```bash
# 1. Install
pip install -r requirements.txt

# 2. Download dataset
python src/data/downloader.py

# 3. Convert to Parquet
python src/data/converter.py

# 4. Generate stats
python src/data/statistics.py

# 5. Try examples
python examples/demo_track_similarity.py
```

## 📊 Data Pipeline Flow

```
┌──────────────────────────────────────────────────────────────┐
│                    DATA PIPELINE STAGES                       │
└──────────────────────────────────────────────────────────────┘

Stage 1: INGESTION
  Input:  Kaggle API
  Output: data/*.json (35GB)
  Time:   5-10 minutes

  ↓

Stage 2: TRANSFORMATION
  Input:  data/*.json (35GB)
  Output: mpd_parquet/*.parquet (8GB)
  Time:   2-3 minutes

  ↓

Stage 3: ANALYSIS
  Input:  mpd_parquet/*.parquet
  Output: output/*.png (5 visualizations)
  Time:   1-2 minutes

  ↓

Stage 4: MODELS (Optional)
  Input:  mpd_parquet/*.parquet
  Output: models/*.pkl (500MB)
  Time:   5-10 minutes

  ↓

Stage 5: RECOMMENDATIONS
  Input:  models/*.pkl (or compute on-the-fly)
  Output: Real-time recommendations
  Time:   <10ms per query
```

## 📁 Key Files

| File | Purpose |
|------|---------|
| `pipeline_orchestrator.py` | Run complete pipeline |
| `config.py` | Configure paths and parameters |
| `src/data/` | Data processing (Tasks 1-2) |
| `src/similarity/` | Similarity engines (Tasks 3-5) |
| `examples/` | Demo scripts |
| `notebooks/` | Jupyter notebook |
| `PIPELINE.md` | Detailed architecture |

## 🎯 Common Tasks

### Generate Statistics Only

```bash
python pipeline_orchestrator.py --mode stats-only
```

### Train and Save Models

```bash
python pipeline_orchestrator.py --mode full --train-models
```

### Run Interactive Demo

```bash
# Track similarity
python examples/demo_track_similarity.py

# Playlist similarity
python examples/demo_playlist_similarity.py

# Track recommendations
python examples/demo_continuation.py
```

### Use Jupyter Notebook

```bash
jupyter notebook notebooks/01_complete_analysis.ipynb
```

## 🔧 Troubleshooting

### Issue: Java not found

```bash
# Install Java 17
brew install openjdk@17

# Set environment variables
export JAVA_HOME="/opt/homebrew/opt/openjdk@17"
export PATH="$JAVA_HOME/bin:$PATH"
```

### Issue: Out of memory

Edit `config.py`:
```python
SPARK_CONFIG["spark.driver.memory"] = "4g"  # Reduce from 8g
```

### Issue: Dataset download fails

Download manually from:
https://www.kaggle.com/datasets/himanshuwagh/spotify-million/

Then set in `config.py`:
```python
MANUAL_DATA_PATH = "/path/to/downloaded/data"
```

## 💡 Quick Examples

### Example 1: Compare Two Tracks

```python
from src.similarity.track_similarity import TrackSimilarity

track_sim = TrackSimilarity(method='feature_based')

track1 = {
    'artist_name': 'The Beatles',
    'duration_ms': 180000,
    'album_name': 'Abbey Road'
}

track2 = {
    'artist_name': 'The Beatles',
    'duration_ms': 170000,
    'album_name': 'Abbey Road'
}

similarity = track_sim.feature_based_similarity(track1, track2)
print(f"Similarity: {similarity:.4f}")  # ~0.98 (very similar)
```

### Example 2: Get Track Recommendation

```python
from src.utils.data_loader import load_sample_playlists
from src.similarity.playlist_continuation import PlaylistContinuation

# Load sample data
playlists = load_sample_playlists(n=10)

# Get recommendation
continuation = PlaylistContinuation()
input_playlist = playlists[0]
candidates = playlists[1]['tracks'][:20]

best_track, score = continuation.suggest_track(input_playlist, candidates)
print(f"Recommended: {best_track['track_name']} (score: {score:.4f})")
```

## 📚 Next Steps

1. **Explore the data**: Check `output/*.png` for visualizations
2. **Read the docs**: See `PIPELINE.md` for architecture details
3. **Try examples**: Run scripts in `examples/`
4. **Customize**: Edit `config.py` for your needs
5. **Experiment**: Use the Jupyter notebook for interactive exploration

## 🎓 Project Structure

```
INFO-H600-final-project/
│
├── pipeline_orchestrator.py  ← Start here!
├── config.py                  ← Configure paths
│
├── src/                       ← Source code
│   ├── data/                  ← Tasks 1-2
│   ├── similarity/            ← Tasks 3-5
│   └── utils/
│
├── examples/                  ← Demo scripts
├── notebooks/                 ← Jupyter notebook
│
├── data/                      ← Raw JSON (35GB)
├── mpd_parquet/              ← Processed data (8GB)
├── models/                    ← Trained models (500MB)
├── output/                    ← Visualizations (5MB)
│
├── README.md                  ← Full documentation
├── PIPELINE.md               ← Pipeline architecture
└── QUICKSTART.md             ← This file
```

## 📞 Help

- **Full docs**: See `README.md`
- **Pipeline details**: See `PIPELINE.md`
- **Issues**: Check the troubleshooting section above
