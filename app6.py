import streamlit as st
import numpy as np
import json
import faiss
from audio_processor5 import load_audio
from feature_extractor5 import extract_features
from faiss_engine6 import search_faiss

INDEX_FILE = "faiss_index6.index"
METADATA_FILE = "filenames6.json"

st.title("🎵 Music Similarity Engine V6 (FAISS Powered)")

uploaded_file = st.file_uploader("Upload audio file", type=["mp3", "wav"])

if uploaded_file:

    with open("temp6.wav", "wb") as f:
        f.write(uploaded_file.read())

    y, sr = load_audio("temp6.wav")
    query_vector = extract_features(y, sr)

    index = faiss.read_index(INDEX_FILE)

    with open(METADATA_FILE, "r") as f:
        filenames = json.load(f)

    indices, scores = search_faiss(index, query_vector, top_k=5)

    st.subheader("🔎 Top 5 Similar Tracks (FAISS Search)")

    for idx, score in zip(indices, scores):
        st.write(f"{filenames[idx]} — Similarity: {score:.4f}")