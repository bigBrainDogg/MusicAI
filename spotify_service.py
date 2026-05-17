import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

# 🔐 PASTE YOUR REAL CREDENTIALS
CLIENT_ID = "YOUR_CLIENT_ID"
CLIENT_SECRET = "YOUR_CLIENT_SECRET"

auth_manager = SpotifyClientCredentials(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET
)

sp = spotipy.Spotify(auth_manager=auth_manager)


def extract_track_id(url):
    if "track/" in url:
        return url.split("track/")[1].split("?")[0]
    return url


def get_track_data(spotify_url):
    track_id = extract_track_id(spotify_url)

    track = sp.track(track_id)

    return {
        "track_id": track_id,
        "name": track["name"],
        "artist": track["artists"][0]["name"],
        "album": track["album"]["name"],
        "album_cover": track["album"]["images"][0]["url"],
        "popularity": track["popularity"],
        "duration_ms": track["duration_ms"],
        "preview_url": track["preview_url"]
    }


def get_recommendations(track_id):
    recommendations = sp.recommendations(
        seed_tracks=[track_id],
        limit=5
    )

    results = []
    for track in recommendations["tracks"]:
        results.append({
            "name": track["name"],
            "artist": track["artists"][0]["name"]
        })

    return results
