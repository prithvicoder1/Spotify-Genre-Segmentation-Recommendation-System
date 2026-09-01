from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.artwork import spotify_artwork
from app.recommender import Recommender
from app.schemas import Recommendation, RecommendationRequest, Track

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger("spotify-recommender")
ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = Recommender(Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts")))
    logger.info("Loaded %s tracks", len(app.state.recommender.catalog))
    yield


app = FastAPI(title="Spotify Genre Recommender", version="1.1.0", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    response = await call_next(request)
    logger.info("%s %s %s", request.method, request.url.path, response.status_code)
    return response


@app.exception_handler(RuntimeError)
async def runtime_error(_: Request, exc: RuntimeError):
    logger.exception("Runtime error")
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/api/health")
def health(request: Request):
    return {
        "status": "ok",
        "tracks": len(request.app.state.recommender.catalog),
        "model_version": 2,
    }


@app.get("/api/tracks/search", response_model=list[Track])
def search(
    request: Request,
    q: str = Query(min_length=1, max_length=120),
    limit: int = Query(8, ge=1, le=20),
):
    return request.app.state.recommender.search(q, limit)


@app.get("/api/genres", response_model=list[str])
def genres(request: Request):
    return sorted(request.app.state.recommender.catalog.track_genre.dropna().unique().tolist())


@app.post("/api/recommendations", response_model=list[Recommendation])
def recommendations(payload: RecommendationRequest, request: Request):
    try:
        return request.app.state.recommender.recommend(payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Seed track was not found") from exc


@app.get("/api/model/metrics")
def metrics(request: Request):
    return request.app.state.recommender.metrics


@app.get("/api/tracks/{track_id}/artwork", include_in_schema=False)
def artwork(track_id: str):
    return RedirectResponse(
        spotify_artwork(track_id) or "/static/artwork-fallback.svg",
        status_code=307,
        headers={"Cache-Control": "public, max-age=86400"},
    )


app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")
