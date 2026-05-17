import os
import subprocess
import uuid

NODE_PATH = r"C:\Program Files\nodejs\node.exe"

def download_audio(url):
    os.makedirs("temp", exist_ok=True)

    # Unique filename every time
    unique_id = str(uuid.uuid4())[:8]
    output_template = f"temp/song_{unique_id}.%(ext)s"

    command = [
        "yt-dlp",
        "--js-runtimes",
        f"node:{NODE_PATH}",
        "-x",
        "--audio-format",
        "wav",
        "-o",
        output_template,
        url
    ]

    subprocess.run(command, check=True)

    # Final wav filename
    final_path = f"temp/song_{unique_id}.wav"
    return final_path