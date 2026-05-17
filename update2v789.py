import streamlit as st
import numpy as np
import faiss
import json
import tempfile
import os
import librosa
import librosa.display
import soundfile as sf
import matplotlib.pyplot as plt
from mutagen.easyid3 import EasyID3

from feature_extractor71 import extract_embedding
from feature_extractor8 import extract_harmonic_embedding

# -------------------- DATASET PATH --------------------
DATASET_PATH = r"C:\Users\arkad\projects\final_year_project\musicaiapp\fma_small"

st.set_page_config(page_title="MusicAI Hybrid Search", layout="wide")
st.title("🎵 MusicAI Similar Track Comparison (V7 vs V8 vs V9)")

# -------------------- PREVIEW SLIDER --------------------
preview_duration = st.slider(
    "Select Preview Length (seconds)",
    min_value=5,
    max_value=30,
    value=15
)

# -------------------- LOAD FAISS INDEXES --------------------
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

# -------------------- READ MP3 METADATA --------------------
def get_song_info_from_mp3(filepath):
    try:
        audio = EasyID3(filepath)
        title = audio.get("title", ["Unknown Title"])[0]
        artist = audio.get("artist", ["Unknown Artist"])[0]
        return title, artist
    except:
        return "Unknown Title", "Unknown Artist"


# -------------------- FILE UPLOADER --------------------
uploaded_file = st.file_uploader(
    "Upload a music file (.mp3 or .wav)",
    type=["mp3", "wav"]
)

# -------------------- MAIN LOGIC --------------------
if uploaded_file is not None:

    # Create temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # Display uploaded audio
    st.subheader("🎧 Uploaded Track")
    st.audio(uploaded_file)

    # -------------------- UPLOADED SPECTROGRAM --------------------
    try:
        y_upload, sr_upload = librosa.load(
            tmp_path,
            sr=None,
            duration=preview_duration
        )

        st.markdown("### 📊 Uploaded Track Spectrogram")

        S = librosa.feature.melspectrogram(
            y=y_upload,
            sr=sr_upload,
            n_mels=128,
            fmax=8000
        )

        S_dB = librosa.power_to_db(S, ref=np.max)

        fig_upload, ax_upload = plt.subplots()
        img = librosa.display.specshow(
            S_dB,
            sr=sr_upload,
            x_axis='time',
            y_axis='mel',
            ax=ax_upload
        )

        fig_upload.colorbar(img, ax=ax_upload, format="%+2.0f dB")
        ax_upload.set_title("Log-Mel Spectrogram")

        st.pyplot(fig_upload)

    except Exception as e:
        st.error(f"Error plotting uploaded spectrogram: {e}")

    # -------------------- FEATURE EXTRACTION --------------------
    emb7 = extract_embedding(tmp_path).astype("float32").reshape(1, -1)
    emb8 = extract_harmonic_embedding(tmp_path).astype("float32").reshape(1, -1)
    emb9 = np.hstack((emb7, emb8)).astype("float32")

    # -------------------- SEARCH --------------------
    D7, I7 = index7.search(emb7, 1)
    D8, I8 = index8.search(emb8, 1)
    D9, I9 = index9.search(emb9, 1)

    # -------------------- DISPLAY FUNCTION --------------------
    def display_result(filename, title, distance):

        # Handle folder structure
        if "/" in filename or "\\" in filename:
            full_path = os.path.join(DATASET_PATH, filename)
            song_name = os.path.basename(filename)
        else:
            folder = filename[:3]
            full_path = os.path.join(DATASET_PATH, folder, filename)
            song_name = filename

        if not os.path.exists(full_path):
            st.error(f"{title} file not found at: {full_path}")
            return

        song_title, artist = get_song_info_from_mp3(full_path)

        try:
            y, sr = librosa.load(
                full_path,
                sr=None,
                duration=preview_duration
            )

            st.subheader(title)
            st.write(f"🎵 Recommended Song: **{song_title}**")
            st.write(f"👤 Contributing Artist: **{artist}**")
            st.write(f"📁 File: {song_name}")
            st.write(f"Similarity Distance: {distance:.4f}")

            # Audio preview
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
                sf.write(tmp_audio.name, y, sr)
                st.audio(tmp_audio.name)

            # Spectrogram
            S = librosa.feature.melspectrogram(
                y=y,
                sr=sr,
                n_mels=128,
                fmax=8000
            )

            S_dB = librosa.power_to_db(S, ref=np.max)

            fig, ax = plt.subplots()
            img = librosa.display.specshow(
                S_dB,
                sr=sr,
                x_axis='time',
                y_axis='mel',
                ax=ax
            )

            fig.colorbar(img, ax=ax, format="%+2.0f dB")
            ax.set_title("Log-Mel Spectrogram")

            st.pyplot(fig)

        except Exception as e:
            st.error(f"Error loading recommended track: {e}")

    # -------------------- DISPLAY RESULTS --------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        display_result(
            filenames7[I7[0][0]],
            "🔹 Version 7 Result",
            float(D7[0][0])
        )

    with col2:
        display_result(
            filenames8[I8[0][0]],
            "🔹 Version 8 Result",
            float(D8[0][0])
        )

    with col3:
        display_result(
            filenames9[I9[0][0]],
            "🔹 Version 9 Hybrid Result",
            float(D9[0][0])
        )

    os.remove(tmp_path)