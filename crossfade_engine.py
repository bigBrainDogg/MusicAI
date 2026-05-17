import librosa
import numpy as np
import soundfile as sf

def create_crossfade(song_a_path, song_b_path, output_path="mix_output.wav", duration=16):
    # Load audio
    y_a, sr_a = librosa.load(song_a_path, sr=None)
    y_b, sr_b = librosa.load(song_b_path, sr=None)

    # Make sure sample rates match
    if sr_a != sr_b:
        y_b = librosa.resample(y_b, orig_sr=sr_b, target_sr=sr_a)
        sr = sr_a
    else:
        sr = sr_a

    # Number of samples for 8 seconds
    samples = int(duration * sr)

    # Slice segments
    segment_a = y_a[-samples:] if len(y_a) > samples else y_a
    segment_b = y_b[:samples] if len(y_b) > samples else y_b

    # Match lengths
    min_len = min(len(segment_a), len(segment_b))
    segment_a = segment_a[:min_len]
    segment_b = segment_b[:min_len]

    # Create fade curves
    fade_out = np.linspace(1, 0, min_len)
    fade_in = np.linspace(0, 1, min_len)

    # Apply fades
    crossfaded = (segment_a * fade_out) + (segment_b * fade_in)

    # Normalize to prevent clipping
    crossfaded = crossfaded / np.max(np.abs(crossfaded))

    # Save file
    sf.write(output_path, crossfaded, sr)

    return output_path