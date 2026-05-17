import librosa
import numpy as np

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)

    # -------- Better Tempo Detection --------
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr)

    if isinstance(tempo, np.ndarray):
        tempo = float(tempo[0])

    tempo = round(tempo, 2)

    # -------- Better Key Detection --------
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    key_index = np.argmax(chroma_mean)

    keys = ['C', 'C#', 'D', 'D#', 'E', 'F',
            'F#', 'G', 'G#', 'A', 'A#', 'B']

    key = keys[int(key_index)]

    # -------- Energy Feature (for future mixing) --------
    rms = librosa.feature.rms(y=y)
    energy = float(np.mean(rms))

    return {
        "tempo": tempo,
        "key": key,
        "energy": round(energy, 5)
    }