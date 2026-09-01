from __future__ import annotations

import json
import re
import ssl
from functools import lru_cache
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

import certifi

TRACK_ID = re.compile(r"^[A-Za-z0-9]{22}$")


@lru_cache(maxsize=4096)
def spotify_artwork(track_id: str) -> str | None:
    if not TRACK_ID.fullmatch(track_id):
        return None
    track_url = f"https://open.spotify.com/track/{track_id}"
    request = Request(
        f"https://open.spotify.com/oembed?url={quote(track_url, safe='')}",
        headers={"User-Agent": "SoundSpace/1.1"},
    )
    try:
        with urlopen(
            request, timeout=4, context=ssl.create_default_context(cafile=certifi.where())
        ) as response:
            thumbnail = json.load(response).get("thumbnail_url")
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(thumbnail, str):
        return None
    parsed = urlparse(thumbnail)
    host = parsed.hostname or ""
    if parsed.scheme != "https" or not (host == "i.scdn.co" or host.endswith(".spotifycdn.com")):
        return None
    return thumbnail
