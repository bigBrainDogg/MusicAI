import streamlit as st
import numpy as np
import faiss
import json
import tempfile
import os

from feature_extractor71 import extract_embedding
from feature_extractor8 import extract_harmonic_embedding

st.set_page_config(page_title="MusicAI Hybrid Search", layout="wide")

st.title("🎵 MusicAI Version Comparison")
st.write("Compare Version 7 (Deep), Version 8 (Harmonic), and Version 9 (Hybrid)")

# -------- LOAD MODELS --------
@st.cache_resource
def load_models():
    index7 = faiss.read_index("faiss_index7.index")
    index8 = faiss.read_index("faiss_index8.index")
    index9 = faiss.read_index("faiss_index9.index")

    with open("filenames7.json", "r") as f:
        filenames7 = json.load(f)

    with open("filenames8.json", "r") as f:
        filenames8 = json.load(f)

    with open("filenames9.json", "r") as f:
        filenames9 = json.load(f)

    return index7, index8, index9, filenames7, filenames8, filenames9


index7, index8, index9, filenames7, filenames8, filenames9 = load_models()

# -------- FILE UPLOAD --------
uploaded_file = st.file_uploader("Upload a music file (.mp3)", type=["mp3", "wav"])

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.audio(uploaded_file)

    # Extract features
    emb7 = extract_embedding(tmp_path).astype("float32").reshape(1, -1)
    emb8 = extract_harmonic_embedding(tmp_path).astype("float32").reshape(1, -1)
    emb9 = np.hstack((emb7, emb8)).astype("float32")

    k = 5

    D7, I7 = index7.search(emb7, k)
    D8, I8 = index8.search(emb8, k)
    D9, I9 = index9.search(emb9, k)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("🔹 Version 7 (Deep)")
        for idx in I7[0]:
            st.write(filenames7[idx])

    with col2:
        st.subheader("🔹 Version 8 (Harmonic)")
        for idx in I8[0]:
            st.write(filenames8[idx])

    with col3:
        st.subheader("🔹 Version 9 (Hybrid)")
        for idx in I9[0]:
            st.write(filenames9[idx])

    os.remove(tmp_path)