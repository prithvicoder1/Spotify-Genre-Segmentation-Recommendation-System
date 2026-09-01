<div align="center">

# 🎧 SoundSpace

### Spotify Genre Segmentation & Hybrid Music Recommendation

Discover tracks through audio similarity, genre-aware clustering, metadata NLP, mood, and energy—not personal listening history.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_SoundSpace-1DB954?style=for-the-badge&logo=render&logoColor=white)](https://spotify-genre-segmentation.onrender.com/)
[![API Docs](https://img.shields.io/badge/FastAPI-Interactive_Docs-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://spotify-genre-segmentation.onrender.com/docs)

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.116-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Render](https://img.shields.io/badge/Deployed_on-Render-46E3B7?logo=render&logoColor=black)](https://spotify-genre-segmentation.onrender.com/)
[![CI](https://github.com/prithvicoder1/Spotify-Genre-Segmentation-Recommendation-System/actions/workflows/ci.yml/badge.svg)](https://github.com/prithvicoder1/Spotify-Genre-Segmentation-Recommendation-System/actions/workflows/ci.yml)

> **Live application:** [spotify-genre-segmentation.onrender.com](https://spotify-genre-segmentation.onrender.com/)

</div>

---

## ✨ Why SoundSpace?

SoundSpace combines several useful signals to produce coherent recommendations while keeping discovery controls in the user's hands.

- **81,154 cleaned tracks** across **114 genres**
- **Hybrid ranking** from audio similarity, TF-IDF metadata similarity, genre affinity, clustering, and a bounded popularity tie-breaker
- **Album artwork** loaded at display time through Spotify's official oEmbed endpoint
- **Mood, energy, genre, explicit-content, and diversity filters**
- **Same-artist and duplicate suppression** for more useful discovery
- **Explainable results** with reasons such as shared genre and similar audio profile
- **Responsive and accessible UI** built with plain HTML, CSS, and JavaScript
- **Typed production API**, checksum-verified artifacts, Docker image, CI, and Render deployment

> SoundSpace is an independent educational project. It is not affiliated with or endorsed by Spotify and does not stream audio.

## 🧠 How recommendations work

```mermaid
flowchart LR
    A[Kaggle Spotify CSV<br/>114,000 tracks] --> B[Validate and clean]
    B --> C[Deduplicate<br/>81,154 tracks]
    C --> D[Standardize audio features]
    D --> E[K-Means genre segmentation]
    C --> F[TF-IDF metadata index]
    E --> G[Versioned model artifacts]
    F --> G
    H[Selected seed track + filters] --> I[Hybrid ranker]
    G --> I
    I --> J[Relevant and diverse recommendations]
    J --> K[FastAPI + HTML/CSS/JS]
```

| Signal | Role |
|---|---|
| Audio-feature similarity | Matches danceability, energy, valence, tempo, loudness, acousticness, and related characteristics |
| TF-IDF similarity | Connects track, artist, album, and genre metadata |
| Genre affinity | Keeps the recommendation list musically coherent |
| K-Means cluster affinity | Adds broader listening-profile similarity |
| Popularity tie-breaker | Resolves close scores without dominating the ranking |

## 📊 Model results

The training notebook compares several K-Means configurations and selects the strongest sampled silhouette score.

| Metric | Result |
|---|---:|
| Source rows | 114,000 |
| Clean, deduplicated rows | 81,154 |
| Genres retained | 114 |
| Selected clusters | 8 |
| Silhouette score | 0.1466 |
| Calinski–Harabasz score | 1,276.33 |
| Davies–Bouldin score | 1.6441 |

See the executed [training notebook](notebooks/training.ipynb) and machine-readable [metrics](artifacts/metrics.json).

## 🛠️ Technology stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, vanilla JavaScript |
| API | Python, FastAPI, Pydantic, Uvicorn |
| ML and NLP | pandas, NumPy, scikit-learn, SciPy, TF-IDF, K-Means |
| Model artifacts | Joblib/PKL, NumPy, compressed sparse matrices and catalog |
| Experimentation | Jupyter Notebook |
| Testing and quality | Pytest, coverage, Ruff, GitHub Actions |
| Packaging and hosting | Docker, Render Blueprint |

## 🚀 Run locally

### Python

```bash
git clone https://github.com/prithvicoder1/Spotify-Genre-Segmentation-Recommendation-System.git
cd Spotify-Genre-Segmentation-Recommendation-System

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000). Interactive API documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

### Docker

```bash
docker build -t soundspace .
docker run --rm -p 8000:8000 soundspace
```

The container runs as a non-root user, binds to Render's `$PORT`, and includes a `/api/health` health check.

## 📓 Reproduce the training pipeline

The raw Kaggle CSV and credentials are intentionally excluded from Git.

```bash
mkdir -p data/raw
kaggle datasets download maharshipandya/-spotify-tracks-dataset \
  -p data/raw --unzip

sha256sum data/raw/dataset.csv
# b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd

python -m ml.pipeline
```

Training uses [Maharshi Pandya's Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset), containing 114,000 tracks and 21 columns. `artifacts/manifest.json` records dataset provenance, the exact feature order, dependency version, and a SHA-256 checksum for every deployed artifact.

To rerun the documented experiment interactively:

```bash
jupyter notebook notebooks/training.ipynb
```

## 🔌 API

Base URL: `https://spotify-genre-segmentation.onrender.com`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service readiness, model version, and catalog size |
| `GET` | `/api/tracks/search?q=...` | NLP-assisted search by track, artist, album, or genre |
| `GET` | `/api/genres` | Sorted list of available genres |
| `POST` | `/api/recommendations` | Filtered hybrid recommendations |
| `GET` | `/api/model/metrics` | Training and clustering results |
| `GET` | `/docs` | Interactive OpenAPI documentation |

```bash
curl -X POST \
  https://spotify-genre-segmentation.onrender.com/api/recommendations \
  -H 'content-type: application/json' \
  -d '{
    "track_id": "1EzrEOXmMH3G43AXT1y7pA",
    "limit": 10,
    "mood": "positive",
    "energy": "medium",
    "allow_explicit": false,
    "diversity": 0.25
  }'
```

## 🗂️ Project structure

```text
.
├── app/
│   ├── main.py                 # FastAPI application and routes
│   ├── recommender.py          # Hybrid ranking and filtering
│   ├── schemas.py              # Typed request/response models
│   ├── artwork.py              # Safe Spotify oEmbed artwork resolver
│   └── static/                 # HTML, CSS, JavaScript and fallback artwork
├── ml/
│   └── pipeline.py             # Cleaning, training, evaluation and export
├── notebooks/
│   └── training.ipynb          # Executed training workflow
├── artifacts/                  # Versioned deployable model bundle
├── tests/                      # API, ranking, artwork and preprocessing tests
├── Dockerfile                  # Multi-stage non-root container
├── render.yaml                 # Render Blueprint configuration
└── .github/workflows/ci.yml    # Lint, tests, artifact and Docker checks
```

## ✅ Quality checks

```bash
ruff check .
python -m pytest --cov=app --cov=ml --cov-report=term-missing
docker build -t soundspace .
```

GitHub Actions runs the same lint, test, artifact-integrity, and Docker-build checks on every push to `main`.

## ☁️ Deployment

The repository is deployed as one Docker web service using [Render](https://render.com/). The included `render.yaml` defines the service and health check, while FastAPI serves both the API and static frontend from a single origin.

Free Render services can sleep when idle, so the first request may take a little longer.

## ⚠️ Limitations

- Recommendations use a static historical dataset rather than current Spotify listening trends.
- Clustering metrics measure geometric separation, not subjective satisfaction or fairness.
- Album artwork is fetched only for display and is never used to train the model.
- Spotify oEmbed availability can vary by market; unavailable artwork uses a local fallback.
- Joblib/PKL files should only be loaded from the repository's checksum-verified artifact bundle.

## 📄 License and attribution

Application code is available under the [MIT License](LICENSE). Dataset usage remains subject to the dataset's Kaggle license and attribution terms. Spotify metadata and artwork link back to the applicable Spotify track.

---

<div align="center">

Built with Python, machine learning, and a lot of music. 🎵

[Try the live app](https://spotify-genre-segmentation.onrender.com/) · [Explore the API](https://spotify-genre-segmentation.onrender.com/docs) · [View the notebook](notebooks/training.ipynb)

</div>
