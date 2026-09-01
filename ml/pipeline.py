from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler, normalize

DATASET_URL = "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset"
DATASET_SHA256 = "b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd"
FEATURES = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]
REQUIRED = [
    "track_id",
    "artists",
    "album_name",
    "track_name",
    "popularity",
    "duration_ms",
    "explicit",
    *FEATURES,
    "time_signature",
    "track_genre",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_data(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(missing)}")
    data = frame[REQUIRED].copy()
    text_columns = ["track_id", "artists", "album_name", "track_name", "track_genre"]
    for column in text_columns:
        data[column] = data[column].fillna("").astype(str).str.strip()
    data = data[(data.track_id != "") & (data.track_name != "") & (data.artists != "")]
    for column in FEATURES + ["popularity", "duration_ms", "time_signature"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["explicit"] = data["explicit"].astype(str).str.lower().eq("true")
    bounds = {
        "popularity": (0, 100),
        "duration_ms": (1, 7_200_000),
        "danceability": (0, 1),
        "energy": (0, 1),
        "key": (-1, 11),
        "loudness": (-80, 10),
        "mode": (0, 1),
        "speechiness": (0, 1),
        "acousticness": (0, 1),
        "instrumentalness": (0, 1),
        "liveness": (0, 1),
        "valence": (0, 1),
        "tempo": (0, 300),
        "time_signature": (0, 7),
    }
    valid = data[list(bounds)].notna().all(axis=1)
    for column, (low, high) in bounds.items():
        valid &= data[column].between(low, high)
    data = data[valid].copy()
    data["dedupe_key"] = (
        data.track_name.str.casefold().str.replace(r"\W+", "", regex=True)
        + "|"
        + data.artists.str.casefold().str.replace(r"\W+", "", regex=True)
    )
    data = data.sort_values("popularity", ascending=False).drop_duplicates("track_id")
    data = data.drop_duplicates("dedupe_key").drop(columns="dedupe_key").reset_index(drop=True)
    return data


def _metrics(values: np.ndarray, labels: np.ndarray, sample_size: int = 10_000) -> dict:
    rng = np.random.default_rng(42)
    idx = rng.choice(len(values), min(sample_size, len(values)), replace=False)
    sample, sample_labels = values[idx], labels[idx]
    return {
        "silhouette": round(float(silhouette_score(sample, sample_labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(sample, sample_labels)), 2),
        "davies_bouldin": round(float(davies_bouldin_score(sample, sample_labels)), 4),
    }


def train(dataset: Path, output: Path) -> dict:
    if file_sha256(dataset) != DATASET_SHA256:
        raise ValueError("Dataset checksum does not match the documented Kaggle version")
    output.mkdir(parents=True, exist_ok=True)
    data = clean_data(pd.read_csv(dataset))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data[FEATURES]).astype("float32")
    comparisons = {}
    for clusters in (8, 12, 16):
        candidate = KMeans(n_clusters=clusters, random_state=42, n_init=10).fit(scaled)
        comparisons[str(clusters)] = _metrics(scaled, candidate.labels_)
    selected_k = max(comparisons, key=lambda key: comparisons[key]["silhouette"])
    model = KMeans(n_clusters=int(selected_k), random_state=42, n_init=10).fit(scaled)
    data["cluster"] = model.labels_.astype("int16")
    text = (
        data[["track_name", "artists", "album_name", "track_genre"]]
        .fillna("")
        .agg(" ".join, axis=1)
    )
    vectorizer = TfidfVectorizer(
        strip_accents="unicode", lowercase=True, ngram_range=(1, 2), min_df=2, max_features=35_000
    )
    text_matrix = vectorizer.fit_transform(text).astype("float32")
    np.save(output / "features.npy", normalize(scaled).astype("float32"))
    sparse.save_npz(output / "text_matrix.npz", text_matrix)
    data.to_csv(output / "catalog.csv.gz", index=False, compression="gzip")
    joblib.dump(scaler, output / "scaler.pkl")
    joblib.dump(model, output / "kmeans.pkl")
    joblib.dump(vectorizer, output / "tfidf.pkl")
    metrics = {
        "dataset_rows": 114_000,
        "clean_rows": len(data),
        "genres": int(data.track_genre.nunique()),
        "selected_clusters": int(selected_k),
        "selected_metrics": comparisons[selected_k],
        "cluster_comparison": comparisons,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    artifacts = [
        "catalog.csv.gz",
        "features.npy",
        "text_matrix.npz",
        "scaler.pkl",
        "kmeans.pkl",
        "tfidf.pkl",
        "metrics.json",
    ]
    manifest = {
        "version": 1,
        "dataset": {"url": DATASET_URL, "sha256": DATASET_SHA256},
        "python_model_library": f"scikit-learn=={sklearn.__version__}",
        "features": FEATURES,
        "files": {name: file_sha256(output / name) for name in artifacts},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Spotify recommendation artifacts")
    parser.add_argument("--dataset", type=Path, default=Path("data/raw/dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    print(json.dumps(train(args.dataset, args.output), indent=2))


if __name__ == "__main__":
    main()
