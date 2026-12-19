import asyncio, sys, os
from pathlib import Path
sys.path.insert(0, r'C:\Users\fkure\Documents\GitHub\Reolink')
from video_analyzer_mcp import extract_audio, transcribe_audio, validate_path

target_dir = r'D:\Backups\Dickhead Fucking Around Next Door'
output_file = r'C:\Users\fkure\AppData\Local\hermes\cache\scratch\transcriptions.txt'

# Validate the directory
try:
    target_dir = validate_path(target_dir)
except ValueError as e:
    print(f"Validation error: {e}")
    sys.exit(1)

# Find all video files
extensions = ('.mp4', '.avi', '.mkv', '.mov', '.wmv')
videos = sorted([
    f for f in os.listdir(target_dir)
    if f.lower().endswith(extensions)
])

print(f"Found {len(videos)} video files in {target_dir}")

results = []
for i, video_name in enumerate(videos, 1):
    video_path = os.path.join(target_dir, video_name)
    print(f"[{i}/{len(videos)}] Transcribing audio: {video_name}", flush=True)
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = extract_audio(video_path, tmpdir)
            if wav_path is None:
                transcript = "[No audio stream]"
            else:
                transcript = transcribe_audio(wav_path, language=None, translate=False)
        results.append(f"=== {video_name} ===\n{transcript}\n")
        print(f"  -> {transcript[:200]}...", flush=True)
    except Exception as e:
        results.append(f"=== {video_name} ===\nERROR: {e}\n")
        print(f"  -> ERROR: {e}", flush=True)

with open(output_file, 'w', encoding='utf-8') as f:
    f.write('\n'.join(results))

print(f"\nDONE. Transcriptions saved to {output_file}")
