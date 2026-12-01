import requests
import io
import time

base_url = "http://127.0.0.1:8000"

print("Checking Health")
try:
    health = requests.get(base_url + "/health")
    print("Health:", health.status_code, health.text)
except Exception as e:
    print("Error:", e)
    
print("Checking TTS")
try:
    response = requests.post(base_url + "/process/tts", params={"text": "Hello world", "profile": "profile_1", "pitch_steps": 2.0})
    print("TTS:", response.status_code, response.text[:200])
except Exception as e:
    print("Error:", e)
    
print("Checking Voice Upload")
import numpy as np
import soundfile as sf
import tempfile
import os

# The temp file MUST be closed before soundfile writes to the same path:
# on Windows an open NamedTemporaryFile holds an exclusive handle, so writing
# to f.name while the handle is still open raises PermissionError.
fd, tmp_path = tempfile.mkstemp(suffix=".wav")
os.close(fd)
try:
    sr = 16000
    noise = np.random.randn(sr * 1).astype(np.float32) * 0.05
    sf.write(tmp_path, noise, sr)
    with open(tmp_path, "rb") as audio_file:
        files = {"file": ("test_audio.wav", audio_file, "audio/wav")}
        response = requests.post(base_url + "/process/voice", files=files,
                                 params={"pitch_steps": 2.0})
        print("Voice:", response.status_code, response.text[:200])
finally:
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
