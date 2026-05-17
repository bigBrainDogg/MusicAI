import streamlit as st
from audio_processor3 import download_audio
from feature_extractor3 import extract_features
from crossfade_engine import create_crossfade
import os

st.set_page_config(page_title="MusicAI DJ Mixer", layout="centered")

st.title("🎧 MusicAI - 8 Sec Auto DJ Transition")

url_a = st.text_input("Paste Song A YouTube URL")
url_b = st.text_input("Paste Song B YouTube URL")

if st.button("Generate 8-sec Transition"):

    if not url_a or not url_b:
        st.warning("Please paste both URLs.")
    else:
        try:
            with st.spinner("Downloading songs..."):
                song_a_path = download_audio(url_a)
                song_b_path = download_audio(url_b)

            with st.spinner("Extracting features..."):
                features_a = extract_features(song_a_path)
                features_b = extract_features(song_b_path)

            st.success("Songs analyzed!")

            st.markdown("### 🎼 Song A Features")
            st.write(features_a)

            st.markdown("### 🎼 Song B Features")
            st.write(features_b)

            with st.spinner("Creating transition..."):
                output_file = create_crossfade(song_a_path, song_b_path)

            st.success("🎉 Transition Created!")

            # Provide download button
            with open(output_file, "rb") as f:
                st.download_button(
                    label="Download Mixed Transition",
                    data=f,
                    file_name="mix_output.wav",
                    mime="audio/wav"
                )

        except Exception as e:
            st.error(f"Error: {e}")