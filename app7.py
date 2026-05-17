import streamlit as st
import numpy as np
import faiss
import json
import tempfile
from feature_extractor71 import extract_embedding

# Load index
index = faiss.read_index("faiss_index7.index")

with open("filenames7.json", "r") as f:
    filenames = json.load(f)

st.title("🎵 Music Similarity Engine")

uploaded_file = st.file_uploader("Upload an MP3 file", type=["mp3"])

if uploaded_file is not None:
    # Save temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    st.write("Extracting embedding...")
    query_embedding = extract_embedding(temp_path).astype("float32")
    query_embedding = np.expand_dims(query_embedding, axis=0)

    st.write("Searching similar tracks...")
    distances, indices = index.search(query_embedding, 5)

    st.subheader("Top Similar Tracks:")
    for i in range(5):
        st.write(f"{i+1}. {filenames[indices[0][i]]} (Distance: {distances[0][i]:.4f})")