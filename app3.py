import streamlit as st
from audio_processor3 import download_audio
from feature_extractor3 import extract_features

st.set_page_config(page_title="MusicAI v3", layout="centered")

st.title("🎧 MusicAI v3 - Advanced Feature Extractor")

url = st.text_input("Paste YouTube URL")

if st.button("Analyze Song"):

    if not url:
        st.warning("Please paste a valid YouTube URL.")
    else:
        try:
            with st.spinner("Downloading and analyzing..."):
                audio_path = download_audio(url)
                features = extract_features(audio_path)

            st.success("Analysis Complete!")

            st.markdown("### 🎼 Extracted Features")
            st.write(f"**Tempo (BPM):** {features['tempo']}")
            st.write(f"**Key:** {features['key']}")
            st.write(f"**Energy Level:** {features['energy']}")

        except Exception as e:
            st.error(f"Error: {e}")