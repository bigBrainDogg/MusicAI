import librosa

def load_audio(file_path, duration=8):
    y, sr = librosa.load(file_path, duration=duration)
    return y, sr