import faiss
import numpy as np

def build_faiss_index(vectors):

    vectors = vectors.astype("float32")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)  # Inner product (cosine-ready)
    index.add(vectors)

    return index


def search_faiss(index, query_vector, top_k=5):

    query_vector = query_vector.astype("float32").reshape(1, -1)

    scores, indices = index.search(query_vector, top_k)

    return indices[0], scores[0]