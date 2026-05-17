import numpy as np
import librosa

def extract_version10(file_path):
    y, sr = librosa.load(file_path, sr=22050)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    # Normalize across time
    chroma = chroma / (np.sum(chroma, axis=0, keepdims=True) + 1e-6)

    chroma_mean = np.mean(chroma, axis=1)
    chroma_std = np.std(chroma, axis=1)

    # Tonnetz (harmonic relationships)
    tonnetz = librosa.feature.tonnetz(chroma=chroma)
    tonnetz_mean = np.mean(tonnetz, axis=1)

    # Combine
    feature_vector = np.concatenate([
        chroma_mean,
        chroma_std,
        tonnetz_mean
    ])

    # L2 Normalize
    feature_vector = feature_vector / (np.linalg.norm(feature_vector) + 1e-10)

    return feature_vector.astype("float32")