import os
import numpy as np
import json
import faiss
from audio_processor5 import load_audio
from feature_extractor5 import extract_features
from faiss_engine6 import build_faiss_index

DATABASE_FOLDER = "music_database"
FEATURES_FILE = "features6.npy"
METADATA_FILE = "filenames6.json"
INDEX_FILE = "faiss_index6.index"

features_list = []
filenames = []

for file in os.listdir(DATABASE_FOLDER):
    if file.endswith(".mp3") or file.endswith(".wav"):
        path = os.path.join(DATABASE_FOLDER, file)
        print(f"Processing: {file}")

        y, sr = load_audio(path)
        features = extract_features(y, sr)

        features_list.append(features)
        filenames.append(file)

features_array = np.array(features_list)

# Save vectors
np.save(FEATURES_FILE, features_array)

# Save filenames
with open(METADATA_FILE, "w") as f:
    json.dump(filenames, f)

# Build FAISS index
index = build_faiss_index(features_array)
faiss.write_index(index, INDEX_FILE)

print("✅ FAISS database built successfully.")