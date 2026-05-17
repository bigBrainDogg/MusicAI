import numpy as np
import faiss
import json
from feature_extractor7 import extract_embedding

INDEX_FILE = "faiss_index7.index"
FEATURES_FILE = "features7.npy"
FILENAMES_FILE = "filenames7.json"

# Load index
index = faiss.read_index(INDEX_FILE)
embeddings = np.load(FEATURES_FILE)

with open(FILENAMES_FILE, "r") as f:
    filenames = json.load(f)

# 🔹 Change this to any MP3 inside fma_small
query_path = r"C:\Users\arkad\projects\final_year_project\musicaiapp\fma_small\000\000002.mp3"

print("Extracting query embedding...")
query_embedding = extract_embedding(query_path).astype("float32")

query_embedding = np.expand_dims(query_embedding, axis=0)

print("Searching similar songs...")
k = 5
distances, indices = index.search(query_embedding, k)

print("\nTop similar tracks:")
for i in range(k):
    print(f"{i+1}. {filenames[indices[0][i]]}  | Distance: {distances[0][i]}")