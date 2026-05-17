import numpy as np

def cosine_similarity(vec1, vec2):
    denom = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if denom == 0:
        return 0
    return np.dot(vec1, vec2) / denom


def find_similar(query_vector, database_vectors, top_k=3):
    similarities = []

    for i, db_vector in enumerate(database_vectors):
        score = cosine_similarity(query_vector, db_vector)
        similarities.append((i, score))

    similarities.sort(key=lambda x: x[1], reverse=True)

    return similarities[:top_k]