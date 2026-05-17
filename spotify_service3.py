import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

CLIENT_ID = "08d168fbe16244be8333ac6fac6ed998"
CLIENT_SECRET = "5558746c5f474ed5b49ee1bf57941592"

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
        "name": track.get("name", "Unknown"),
        "artist": track.get("artists", [{}])[0].get("name", "Unknown"),
        "album": track.get("album", {}).get("name", "Unknown"),
        "album_cover": track.get("album", {}).get("images", [{}])[0].get("url", ""),
        "popularity": track.get("popularity", "Not Available"),
        "duration_ms": track.get("duration_ms", 0),
        "preview_url": track.get("preview_url", None)
    }


def get_recommendations(track_id):
    recommendations = sp.recommendations(
        seed_tracks=[track_id],
        limit=5
    )

    results = []
    for track in recommendations["tracks"]:
        results.append({
            "name": track.get("name", "Unknown"),
            "artist": track.get("artists", [{}])[0].get("name", "Unknown")
        })

    return results
