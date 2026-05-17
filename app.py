import streamlit as st
from audio_processor import download_audio
from feature_extractor import extract_features

st.title("🎵 MusicAI - Smart Feature Extractor")

url = st.text_input("Paste YouTube URL")

if st.button("Analyze"):
    if url:
        try:
            with st.spinner("Downloading and analyzing..."):
                audio_path = download_audio(url)
                features = extract_features(audio_path)

            st.success("Analysis Complete!")

            st.write("### 🎼 Extracted Features")
            st.write("Tempo (BPM):", features["tempo"])
            st.write("Key:", features["key"])

        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.warning("Please paste a valid URL.")