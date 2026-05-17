import numpy as np
import librosa

def extract_features(y, sr):

    # === MFCC ===
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)

    # === Chroma ===
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # === Spectral Contrast ===
    spectral = librosa.feature.spectral_contrast(y=y, sr=sr)
    spectral_mean = np.mean(spectral, axis=1)

    # === Weighted Combination ===
    feature_vector = np.concatenate([
        mfcc_mean * 1.5,      # timbre importance
        chroma_mean * 1.2,    # harmonic importance
        spectral_mean * 1.0   # texture importance
    ])

    # Safe normalization
    norm = np.linalg.norm(feature_vector)
    if norm == 0:
        return feature_vector
    return feature_vector / norm