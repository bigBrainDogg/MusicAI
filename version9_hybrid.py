import os
import numpy as np
import faiss
import json

# 🔹 Paths
DATASET_PATH = r"C:\Users\arkad\projects\final_year_project\musicaiapp\fma_small"

INDEX_FILE = "faiss_index9.index"
FEATURES_FILE = "features9.npy"
FILENAMES_FILE = "filenames9.json"

print("Loading features...")

# Load existing feature matrices
features7 = np.load("features7.npy")
features8 = np.load("features8.npy")

print("V7 shape:", features7.shape)
print("V8 shape:", features8.shape)

# 🔹 Combine horizontally (hybrid)
hybrid_features = np.hstack((features7, features8)).astype("float32")

print("Hybrid shape:", hybrid_features.shape)

# 🔹 Build FAISS index
dimension = hybrid_features.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(hybrid_features)

# 🔹 Save
faiss.write_index(index, INDEX_FILE)
np.save(FEATURES_FILE, hybrid_features)

# Reuse filenames from v7 (same dataset)
with open("filenames7.json", "r") as f:
    filenames = json.load(f)

with open(FILENAMES_FILE, "w") as f:
    json.dump(filenames, f)

print("✅ Version 9 Hybrid FAISS index built successfully.")