import streamlit as st
from audio_processor import (
    download_clip,
    get_tempo,
    match_tempo,
    crossfade,
    cleanup
)

st.title("🎧 AI Smart Mashup Maker")

song_a = st.text_input("YouTube URL - Song A (Ending)")
song_b = st.text_input("YouTube URL - Song B (Beginning)")

if st.button("Create Mashup"):
    try:
        st.info("Downloading clips...")

        clip_a = download_clip(song_a, "song_a.wav", "*00:00:30-00:01:00")
        clip_b = download_clip(song_b, "song_b.wav", "*00:00:00-00:00:30")

        st.info("Extracting tempo...")

        tempo_a = get_tempo(clip_a)
        tempo_b = get_tempo(clip_b)

        st.write(f"Tempo A: {tempo_a:.2f} BPM")
        st.write(f"Tempo B: {tempo_b:.2f} BPM")

        st.info("Matching tempo...")

        clip_b_matched = match_tempo(clip_b, tempo_a)

        st.info("Mixing tracks...")

        final_mix = crossfade(clip_a, clip_b_matched)

        st.success("Mashup Ready!")

        st.audio(final_mix)

        cleanup()

    except Exception as e:
        st.error(f"Error: {e}")