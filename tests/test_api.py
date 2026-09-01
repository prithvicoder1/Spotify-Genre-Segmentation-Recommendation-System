from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def test_api_contract():
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200 and health.json()["tracks"] > 1000
        tracks = client.get("/api/tracks/search", params={"q": "Jason Mraz", "limit": 3}).json()
        assert tracks
        response = client.post(
            "/api/recommendations",
            json={"track_id": tracks[0]["track_id"], "limit": 5, "allow_explicit": False},
        )
        assert response.status_code == 200
        recommendations = response.json()
        assert len(recommendations) <= 5
        assert all(
            item["track_id"] != tracks[0]["track_id"] and not item["explicit"]
            for item in recommendations
        )
        assert all(item["artwork_url"].endswith("/artwork") for item in recommendations)
        assert sum(item["track_genre"] == tracks[0]["track_genre"] for item in recommendations) >= 2
        assert client.get("/api/genres").status_code == 200
        assert client.get("/api/model/metrics").status_code == 200


def test_validation_and_not_found():
    with TestClient(app) as client:
        assert client.get("/api/tracks/search", params={"q": ""}).status_code == 422
        assert client.post("/api/recommendations", json={"track_id": "missing"}).status_code == 404
        assert (
            client.get("/api/tracks/not-a-track/artwork", follow_redirects=False).headers[
                "location"
            ]
            == "/static/artwork-fallback.svg"
        )


def test_frontend_exists():
    assert (Path("app/static/index.html")).read_text().startswith("<!doctype html>")
