import base64
import json
import urllib.request
import subprocess
import tempfile
import os

tmpdir = tempfile.mkdtemp()
ffmpeg = r"C:\Program Files\Jellyfin\Server\ffmpeg.exe"
video = r"D:\Reolink\2026\12\17\Garage Camera_00_20261217192801.mp4"

result = subprocess.run(
    [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        video,
        "-vf",
        "fps=0.5,scale=720:-2",
        "-frames:v",
        "5",
        os.path.join(tmpdir, "frame_%03d.jpg"),
    ],
    capture_output=True,
    text=True,
    timeout=120,
)

frames = sorted(os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.startswith("frame_"))
print(f"Extracted {len(frames)} frames")

b64_frames = []
for f in frames:
    with open(f, "rb") as fh:
        b64_frames.append(base64.b64encode(fh.read()).decode())

payload = {
    "model": "llava:7b",
    "messages": [
        {
            "role": "user",
            "content": "What is visible in these video frames? Describe any objects, vehicles, people, or activity.",
            "images": b64_frames,
        }
    ],
    "stream": False,
    "keep_alive": 0,
}

req = urllib.request.Request(
    "http://localhost:11434/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
)
try:
    resp = urllib.request.urlopen(req, timeout=180)
    print("Status:", resp.status)
    print(resp.read().decode()[:1500])
except Exception as e:
    print("Error:", e)
    if hasattr(e, "read"):
        print(e.read().decode()[:500])
