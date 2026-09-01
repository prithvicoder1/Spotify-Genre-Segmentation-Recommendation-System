from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Track(BaseModel):
    track_id: str
    track_name: str
    artists: str
    album_name: str
    track_genre: str
    popularity: int
    explicit: bool
    spotify_url: str | None
    artwork_url: str | None


class RecommendationRequest(BaseModel):
    track_id: str = Field(min_length=1, max_length=64)
    limit: int = Field(default=12, ge=1, le=30)
    genre: str | None = Field(default=None, max_length=80)
    mood: Literal["any", "positive", "balanced", "melancholic"] = "any"
    energy: Literal["any", "high", "medium", "low"] = "any"
    allow_explicit: bool = True
    diversity: float = Field(default=0.25, ge=0, le=1)

    @model_validator(mode="after")
    def normalize_genre(self):
        if self.genre is not None:
            self.genre = self.genre.strip() or None
        return self


class Recommendation(Track):
    score: float
    reasons: list[str]
