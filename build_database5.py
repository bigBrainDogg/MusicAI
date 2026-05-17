import os
import numpy as np
import json
from audio_processor5 import load_audio
from feature_extractor5 import extract_features

DATABASE_FOLDER = "music_database"
FEATURES_FILE = "features5.npy"
METADATA_FILE = "filenames5.json"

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

np.save(FEATURES_FILE, features_array)

with open(METADATA_FILE, "w") as f:
    json.dump(filenames, f)

print("✅ V5 Database built successfully.")