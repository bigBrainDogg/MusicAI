import librosa
import numpy as np

def extract_features(file_path):
    y, sr = librosa.load(file_path)

    # Tempo extraction
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    # FIX: handle if tempo is array
    if isinstance(tempo, np.ndarray):
        tempo = tempo.item()

    # Key detection
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    key_index = np.argmax(chroma_mean)

    keys = ['C', 'C#', 'D', 'D#', 'E', 'F',
            'F#', 'G', 'G#', 'A', 'A#', 'B']

    key = keys[int(key_index)]

    return {
        "tempo": float(tempo),
        "key": key
    }