import os
import urllib.request

url = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
output_path = "fma_small.zip"

print("Downloading FMA Small...")
urllib.request.urlretrieve(url, output_path)

print("Download complete.")