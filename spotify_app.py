import streamlit as st
from spotify_feature_extractor import get_track_features, get_recommendations

st.set_page_config(page_title="MusicAI", layout="centered")

st.title("🎵 MusicAI - Spotify Smart Recommender")

spotify_url = st.text_input("Paste Spotify Track URL")

if spotify_url:
    try:
        data = get_track_features(spotify_url)

        st.image(data["album_cover"], width=300)

        st.subheader("🎶 Track Information")
        st.write("**Song:**", data["name"])
        st.write("**Artist:**", data["artist"])
        st.write("**Popularity:**", data["popularity"])

        st.subheader("🎼 Audio Features")
        st.write("Tempo (BPM):", data["tempo"])
        st.write("Key:", data["key"])
        st.write("Energy:", data["energy"])
        st.write("Danceability:", data["danceability"])

        st.subheader("🔥 Spotify Recommended Songs")

        recommendations = get_recommendations(data["track_id"])

        for song in recommendations:
            st.write(f"{song['name']} - {song['artist']}")

    except Exception as e:
        st.error(f"Error: {e}")
