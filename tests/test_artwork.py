from app.artwork import spotify_artwork


def test_artwork_rejects_invalid_track_ids_without_network():
    assert spotify_artwork("not-a-track") is None
