import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

# 🔐 Paste your credentials here
CLIENT_ID = "08d168fbe16244be8333ac6fac6ed998"
CLIENT_SECRET = "5558746c5f474ed5b49ee1bf57941592"

auth_manager = SpotifyClientCredentials(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET
)

sp = spotipy.Spotify(auth_manager=auth_manager)

key_map = ['C', 'C#', 'D', 'D#', 'E', 'F',
           'F#', 'G', 'G#', 'A', 'A#', 'B']


def extract_track_id(url):
    return url.split("/")[-1].split("?")[0]


def get_track_features(spotify_url):
    track_id = extract_track_id(spotify_url)

    features = sp.audio_features(track_id)[0]
    track_info = sp.track(track_id)

    return {
        "track_id": track_id,
        "name": track_info["name"],
        "artist": track_info["artists"][0]["name"],
        "album_cover": track_info["album"]["images"][0]["url"],
        "tempo": round(features["tempo"]),
        "key": key_map[features["key"]],
        "energy": round(features["energy"], 2),
        "danceability": round(features["danceability"], 2),
        "popularity": track_info["popularity"]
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
