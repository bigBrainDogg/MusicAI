import streamlit as st
import numpy as np
import faiss
import json
import tempfile
import os
import librosa
import soundfile as sf

from feature_extractor71 import extract_embedding
from feature_extractor8 import extract_harmonic_embedding

# 🔥 CHANGE THIS to your actual FMA folder
DATASET_PATH = r"C:\Users\arkad\projects\final_year_project\musicaiapp\fma_small"

st.set_page_config(page_title="MusicAI Hybrid Search", layout="wide")
st.title("🎵 MusicAI Similar Track Preview (V7 vs V8 vs V9)")

# -------------------- LOAD MODELS --------------------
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

# -------------------- FILE UPLOAD --------------------
uploaded_file = st.file_uploader("Upload a music file (.mp3 or .wav)", type=["mp3", "wav"])

if uploaded_file is not None:

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.subheader("🎧 Uploaded Track")
    st.audio(uploaded_file)

    # -------------------- EXTRACT FEATURES --------------------
    emb7 = extract_embedding(tmp_path).astype("float32").reshape(1, -1)
    emb8 = extract_harmonic_embedding(tmp_path).astype("float32").reshape(1, -1)
    emb9 = np.hstack((emb7, emb8)).astype("float32")

    # -------------------- SEARCH --------------------
    D7, I7 = index7.search(emb7, 1)
    D8, I8 = index8.search(emb8, 1)
    D9, I9 = index9.search(emb9, 1)

    # -------------------- PREVIEW FUNCTION --------------------
    def play_preview(filename, title, distance):
        # FMA folder fix
        folder = filename[:3]
        full_path = os.path.join(DATASET_PATH, folder, filename)

        if not os.path.exists(full_path):
            st.error(f"{title} file not found at: {full_path}")
            return

        try:
            y, sr = librosa.load(full_path, sr=None, duration=15)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
                sf.write(tmp_audio.name, y, sr)
                st.subheader(title)
                st.write(f"Similarity Distance: {distance:.4f}")
                st.audio(tmp_audio.name)

        except Exception as e:
            st.error(f"Error loading audio: {e}")

    # -------------------- DISPLAY RESULTS --------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        play_preview(
            filenames7[I7[0][0]],
            "🔹 Version 7 Result",
            float(D7[0][0])
        )

    with col2:
        play_preview(
            filenames8[I8[0][0]],
            "🔹 Version 8 Result",
            float(D8[0][0])
        )

    with col3:
        play_preview(
            filenames9[I9[0][0]],
            "🔹 Version 9 Hybrid Result",
            float(D9[0][0])
        )

    os.remove(tmp_path)