import numpy as np
import librosa

def extract_features(y, sr):

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # Spectral Contrast
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    spectral_mean = np.mean(spectral_contrast, axis=1)

    # Combine all features
    feature_vector = np.concatenate([
        mfcc_mean,
        chroma_mean,
        spectral_mean
    ])

    # Normalize
    feature_vector = feature_vector / np.linalg.norm(feature_vector)

    return feature_vector