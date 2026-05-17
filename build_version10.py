import os
import json
import numpy as np
import librosa
import faiss
from tqdm import tqdm

\
AUDIO_FOLDER = r"C:\Users\arkad\projects\final_year_project\musicaiapp\fma_small"
FEATURES_FILE = "features10.npy"
FILENAMES_FILE = "filenames10.json"
FAISS_INDEX_FILE = "faiss_index10.index"


def extract_version10(file_path):
    try:
        y, sr = librosa.load(file_path, sr=22050)

        
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)

        
        chroma = chroma / (np.sum(chroma, axis=0, keepdims=True) + 1e-6)

       
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std = np.std(chroma, axis=1)

       
        tonnetz = librosa.feature.tonnetz(chroma=chroma)
        tonnetz_mean = np.mean(tonnetz, axis=1)

        
        feature_vector = np.concatenate([
            chroma_mean,
            chroma_std,
            tonnetz_mean
        ])

       
        feature_vector = feature_vector / (np.linalg.norm(feature_vector) + 1e-10)

        return feature_vector

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None



features = []
filenames = []

print("Building Version 10 embeddings...")

for root, _, files in os.walk(AUDIO_FOLDER):
    for file in tqdm(files):
        if file.endswith(".mp3"):
            path = os.path.join(root, file)
            vec = extract_version10(path)

            if vec is not None:
                features.append(vec)
                filenames.append(path)

features = np.array(features).astype("float32")

print("Feature shape:", features.shape)

# Save features
np.save(FEATURES_FILE, features)

# Save filenames
with open(FILENAMES_FILE, "w") as f:
    json.dump(filenames, f)


dimension = features.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(features)

faiss.write_index(index, FAISS_INDEX_FILE)

print("Version 10 build complete.")
print("Saved:")
print(" -", FEATURES_FILE)
print(" -", FILENAMES_FILE)
print(" -", FAISS_INDEX_FILE)