import streamlit as st
import numpy as np
import json
from audio_processor5 import load_audio
from feature_extractor5 import extract_features
from similarity_engine5 import find_similar

FEATURES_FILE = "features5.npy"
METADATA_FILE = "filenames5.json"

st.title("🎵 Music Similarity Engine V5")
st.write("Upload a track to find similar songs from database.")

uploaded_file = st.file_uploader("Upload audio file", type=["mp3", "wav"])

if uploaded_file:

    with open("temp5.wav", "wb") as f:
        f.write(uploaded_file.read())

    y, sr = load_audio("temp5.wav")
    query_vector = extract_features(y, sr)

    database_vectors = np.load(FEATURES_FILE)

    with open(METADATA_FILE, "r") as f:
        filenames = json.load(f)

    results = find_similar(query_vector, database_vectors, top_k=5)

    st.subheader("🔎 Top 5 Similar Tracks")

    for index, score in results:
        st.write(f"{filenames[index]} — Similarity: {score:.4f}")