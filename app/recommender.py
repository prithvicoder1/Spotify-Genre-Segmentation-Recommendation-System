from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from app.schemas import Recommendation, RecommendationRequest, Track


class Recommender:
    def __init__(self, artifact_dir: Path):
        manifest_path = artifact_dir / "manifest.json"
        if not manifest_path.exists():
            raise RuntimeError("Model artifacts are missing; run the training pipeline")
        self.manifest = json.loads(manifest_path.read_text())
        for name, expected in self.manifest["files"].items():
            digest = hashlib.sha256((artifact_dir / name).read_bytes()).hexdigest()
            if digest != expected:
                raise RuntimeError(f"Artifact checksum failed: {name}")
        self.catalog = pd.read_csv(artifact_dir / "catalog.csv.gz")
        self.features = np.load(artifact_dir / "features.npy", mmap_mode="r")
        self.text = sparse.load_npz(artifact_dir / "text_matrix.npz")
        self.vectorizer = joblib.load(artifact_dir / "tfidf.pkl")
        self.metrics = json.loads((artifact_dir / "metrics.json").read_text())
        self.by_id = pd.Series(self.catalog.index, index=self.catalog.track_id).to_dict()

    @staticmethod
    def _track(row, score=None, reasons=None):
        values = {
            "track_id": row.track_id,
            "track_name": row.track_name,
            "artists": row.artists,
            "album_name": row.album_name,
            "track_genre": row.track_genre,
            "popularity": int(row.popularity),
            "explicit": bool(row.explicit),
            "spotify_url": f"https://open.spotify.com/track/{row.track_id}"
            if row.track_id
            else None,
            "artwork_url": f"/api/tracks/{row.track_id}/artwork" if row.track_id else None,
        }
        return (
            Recommendation(**values, score=score, reasons=reasons)
            if score is not None
            else Track(**values)
        )

    def search(self, query: str, limit: int) -> list[Track]:
        query = query.strip()
        if not query:
            return []
        vector = self.vectorizer.transform([query])
        scores = (self.text @ vector.T).toarray().ravel()
        best = np.argpartition(scores, -min(limit, len(scores)))[-limit:]
        best = best[np.argsort(scores[best])[::-1]]
        return [self._track(self.catalog.iloc[i]) for i in best if scores[i] > 0]

    def recommend(self, request: RecommendationRequest) -> list[Recommendation]:
        seed_index = self.by_id.get(request.track_id)
        if seed_index is None:
            raise KeyError(request.track_id)
        seed = self.catalog.iloc[seed_index]
        audio = np.asarray(self.features @ self.features[seed_index]).ravel()
        text = (self.text @ self.text[seed_index].T).toarray().ravel()
        cluster = (self.catalog.cluster.to_numpy() == seed.cluster).astype("float32")
        same_genre = (
            self.catalog.track_genre.str.casefold().to_numpy() == str(seed.track_genre).casefold()
        ).astype("float32")
        popularity = self.catalog.popularity.to_numpy(dtype="float32") / 100
        scores = 0.55 * audio + 0.18 * text + 0.17 * same_genre + 0.05 * cluster + 0.05 * popularity
        mask = np.ones(len(self.catalog), dtype=bool)
        mask[seed_index] = False
        mask &= self.catalog.track_id.to_numpy() != seed.track_id
        mask &= self.catalog.artists.str.casefold().to_numpy() != str(seed.artists).casefold()
        if not request.allow_explicit:
            mask &= ~self.catalog.explicit.to_numpy(dtype=bool)
        if request.genre:
            mask &= self.catalog.track_genre.str.casefold().to_numpy() == request.genre.casefold()
        valence = self.catalog.valence.to_numpy()
        if request.mood == "positive":
            mask &= valence >= 0.6
        elif request.mood == "balanced":
            mask &= (valence >= 0.35) & (valence < 0.65)
        elif request.mood == "melancholic":
            mask &= valence < 0.4
        energy = self.catalog.energy.to_numpy()
        if request.energy == "high":
            mask &= energy >= 0.67
        elif request.energy == "medium":
            mask &= (energy >= 0.34) & (energy < 0.67)
        elif request.energy == "low":
            mask &= energy < 0.34
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return []
        ranked = candidates[np.argsort(scores[candidates])[::-1]]
        selected, genre_counts = [], {}
        max_per_genre = max(2, round(request.limit * (1 - 0.55 * request.diversity)))
        for index in ranked:
            genre = self.catalog.iloc[index].track_genre
            if genre_counts.get(genre, 0) >= max_per_genre:
                continue
            selected.append(index)
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
            if len(selected) == request.limit:
                break
        results = []
        for index in selected:
            row = self.catalog.iloc[index]
            reasons = ["Similar audio profile"]
            if row.track_genre == seed.track_genre:
                reasons.append(f"Shared {row.track_genre} genre")
            elif row.cluster == seed.cluster:
                reasons.append("Related listening cluster")
            if row.popularity >= 70:
                reasons.append("Popular pick")
            results.append(self._track(row, round(float(scores[index]), 4), reasons[:3]))
        return results
