import pandas as pd
import pytest

from ml.pipeline import REQUIRED, clean_data


def row(**changes):
    values = dict(
        track_id="1",
        artists="Artist",
        album_name="Album",
        track_name="Song",
        popularity=50,
        duration_ms=180000,
        explicit=False,
        danceability=0.5,
        energy=0.5,
        key=1,
        loudness=-8,
        mode=1,
        speechiness=0.1,
        acousticness=0.2,
        instrumentalness=0,
        liveness=0.1,
        valence=0.6,
        tempo=120,
        time_signature=4,
        track_genre="pop",
    )
    values.update(changes)
    return values


def test_clean_data_deduplicates_and_keeps_popular_release():
    cleaned = clean_data(
        pd.DataFrame([row(track_id="a", popularity=20), row(track_id="b", popularity=80)])
    )
    assert len(cleaned) == 1
    assert cleaned.iloc[0].track_id == "b"


def test_clean_data_rejects_invalid_ranges():
    assert clean_data(pd.DataFrame([row(energy=4)])).empty


def test_clean_data_requires_schema():
    with pytest.raises(ValueError, match="missing columns"):
        clean_data(pd.DataFrame([{REQUIRED[0]: "x"}]))
