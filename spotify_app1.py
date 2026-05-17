import streamlit as st
from spotify_feature_extractor import get_track_data, get_recommendations

st.set_page_config(page_title="MusicAI", layout="centered")

st.title("🎵 MusicAI - Spotify Smart Recommender")

spotify_url = st.text_input("Paste Spotify Track URL")

if spotify_url:
    try:
        data = get_track_data(spotify_url)

        # Album Cover
        st.image(data["album_cover"], width=300)

        st.subheader("🎶 Track Information")
        st.write("**Song:**", data["name"])
        st.write("**Artist:**", data["artist"])
        st.write("**Album:**", data["album"])
        st.write("**Popularity:**", data["popularity"])

        # Duration conversion
        duration_seconds = data["duration_ms"] // 1000
        minutes = duration_seconds // 60
        seconds = duration_seconds % 60
        st.write("**Duration:**", f"{minutes}:{seconds:02d}")

        # Preview audio
        if data["preview_url"]:
            st.audio(data["preview_url"])
        else:
            st.warning("No preview available for this track.")

        # Recommendations
        st.subheader("🔥 Spotify Recommended Songs")

        recommendations = get_recommendations(data["track_id"])

        for song in recommendations:
            st.write(f"{song['name']} - {song['artist']}")

    except Exception as e:
        st.error(f"Error: {e}")
