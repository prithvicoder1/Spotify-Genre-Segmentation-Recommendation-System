# SoundSpace — Spotify Genre Segmentation & Recommendation

A production-ready machine-learning demo that clusters Spotify tracks and recommends music from audio features and metadata. It uses a FastAPI API and a responsive HTML/CSS/JavaScript interface, packaged as one Docker service for Render.

> SoundSpace is an independent educational project. It is not affiliated with or endorsed by Spotify and does not stream audio.

## What it does

- Searches 70k+ deduplicated tracks using TF-IDF over title, artist, album, and genre.
- Produces deterministic hybrid recommendations from audio similarity, K-Means cluster affinity, text similarity, and a small popularity tie-breaker.
- Filters by genre, mood, energy, explicit content, and diversity.
- Displays Spotify album artwork through the official oEmbed endpoint with a local fallback.
- Exposes typed FastAPI endpoints, interactive `/docs`, health checks, and model metrics.

## Architecture

```text
Kaggle CSV -> cleaning/scaling -> K-Means + TF-IDF -> versioned artifacts
                                                        |
Browser UI -> FastAPI endpoints -> hybrid ranker --------+
```

The frontend and API share one process and origin, keeping deployment and CORS simple.

## Dataset and reproducibility

Training uses [Maharshi Pandya's Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset): 114,000 rows, 125 genres, 21 columns. Kaggle lists the database under the Open Database License with contents attributed to their original authors.

```bash
mkdir -p data/raw
kaggle datasets download maharshipandya/-spotify-tracks-dataset -p data/raw --unzip
sha256sum data/raw/dataset.csv
# b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd
python -m ml.pipeline
```

Raw data and credentials are excluded from Git. `artifacts/manifest.json` records checksums, feature order, model-library version, and dataset provenance. The executed notebook lives at `notebooks/training.ipynb`.

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Open <http://localhost:8000>. Run checks with:

```bash
ruff check .
pytest --cov=app --cov=ml
```

## Docker and Render

```bash
docker build -t soundspace .
docker run --rm -p 8000:8000 soundspace
```

Create a Render Blueprint from this repository; `render.yaml` provisions one free Docker web service and checks `/api/health`. Free services may sleep and cold-start.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Artifact readiness and catalog size |
| GET | `/api/tracks/search?q=...` | NLP-assisted track search |
| GET | `/api/genres` | Available genres |
| POST | `/api/recommendations` | Filtered hybrid recommendations |
| GET | `/api/model/metrics` | Training and clustering metrics |

```bash
curl -X POST http://localhost:8000/api/recommendations \
  -H 'content-type: application/json' \
  -d '{"track_id":"1EzrEOXmMH3G43AXT1y7pA","limit":10,"mood":"positive"}'
```

## Limits

- Recommendations reflect a static, historical dataset rather than current Spotify trends.
- Album artwork is fetched at display time and is never used for model training.
- Cluster metrics measure geometric separation, not individual taste or fairness.
- Popularity is only a 5% tie-breaker to reduce feedback-loop bias.
- PKL/joblib files must only be loaded from this repository's checksum-verified artifact set.

## License

Application code is MIT. Dataset use remains subject to the dataset's Kaggle license and attribution terms.
