import numpy as np
import faiss
import json
from feature_extractor71 import extract_embedding
from feature_extractor8 import extract_harmonic_embedding

# -------- LOAD ALL VERSIONS --------
print("Loading indices...")

index7 = faiss.read_index("faiss_index7.index")
features7 = np.load("features7.npy")
with open("filenames7.json", "r") as f:
    filenames7 = json.load(f)

index8 = faiss.read_index("faiss_index8.index")
features8 = np.load("features8.npy")
with open("filenames8.json", "r") as f:
    filenames8 = json.load(f)

index9 = faiss.read_index("faiss_index9.index")
features9 = np.load("features9.npy")
with open("filenames9.json", "r") as f:
    filenames9 = json.load(f)

print("All versions loaded.\n")

# -------- QUERY SONG --------
query_path = input("Enter path of query mp3 file: ")

# Extract features
emb7 = extract_embedding(query_path).astype("float32").reshape(1, -1)
emb8 = extract_harmonic_embedding(query_path).astype("float32").reshape(1, -1)

# Hybrid
emb9 = np.hstack((emb7, emb8)).astype("float32")

k = 5

print("\n🔹 VERSION 7 RESULTS")
D7, I7 = index7.search(emb7, k)
for idx in I7[0]:
    print(filenames7[idx])

print("\n🔹 VERSION 8 RESULTS")
D8, I8 = index8.search(emb8, k)
for idx in I8[0]:
    print(filenames8[idx])

print("\n🔹 VERSION 9 RESULTS (HYBRID)")
D9, I9 = index9.search(emb9, k)
for idx in I9[0]:
    print(filenames9[idx])