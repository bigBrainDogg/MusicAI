import os
import subprocess

# CHANGE THIS if your node path is different
NODE_PATH = r"C:\\Program Files\\nodejs\\node.exe"

def download_audio(url, output_path="temp/song.wav"):
    os.makedirs("temp", exist_ok=True)

    command = [
        "yt-dlp",
        "--js-runtimes",
        f"node:{NODE_PATH}",
        "-x",
        "--audio-format",
        "wav",
        "-o",
        output_path,
        url
    ]

    subprocess.run(command, check=True)
    return output_path