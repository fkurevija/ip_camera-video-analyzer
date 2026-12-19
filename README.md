# IP Camera Video Analyzer

On-demand video analysis for IP camera footage using local vision models via an MCP server. Zero idle GPU: models unload from VRAM immediately after each call.

## Architecture

```
IP Camera (any brand)
    └─ detects person/package/motion
    └─ clips saved to footage directory (by HA automation, FFmpeg script, or manually)

MCP Server (Windows, Hermes)
    └─ reads MP4 clips from footage directory
    └─ FastMCP over stdio
    └─ ffmpeg extracts keyframes (fps=0.5, 720px, max 6 frames)
    └─ optional: faster-whisper transcribes audio (16 kHz mono)
    └─ Ollama vision model (llava:7b, keep_alive: 0)
    └─ model unloads from VRAM immediately after each call
```

## Files

| File | Purpose |
|------|---------|
| `video_analyzer_mcp.py` | FastMCP server with `analyze_video` and `check_clips_by_date` tools |
| `ha_automation_template.yaml` | Home Assistant automation for recording clips on detection |
| `ftp_server.py` | FTPS server — camera upload path (optional) |
| `cleanup_footage.py` | Daily cleanup script (7-day retention, multi-directory) |

## Prerequisites (Windows)

- Python 3.11+
- `ffmpeg` (auto-installed via winget if missing from PATH — Jellyfin's ffmpeg is never used)
- Ollama installed and running (`ollama serve` on port 11434)
- Vision model pulled: `ollama pull llava:7b` (~4 GB, fits on 8 GB RTX 3060 Ti)
- Python packages: `mcp`, `fastmcp`, `faster-whisper`, `httpx`, `numpy`, `easyocr` (see `requirements.txt`)
- Home Assistant (external server, optional) — required if you want camera detection automations to record clips into the footage directory that the MCP server reads from. See `ha_automation_template.yaml` for the automation template.
- CUDA Toolkit 12.x (optional) — required for GPU acceleration with `large-v3` model. Requires `cublas64_12.dll` on PATH.

## Install Python Packages

```cmd
python3 -m pip install -r requirements.txt
```

## Start Ollama

```cmd
ollama serve
ollama pull llava:7b
```

## CUDA / GPU Setup (optional, for faster Whisper transcription)

GPU acceleration is **optional** — `base` on CPU works without it (~2 hours for 265 clips). With CUDA + `large-v3`, the same batch takes ~45–130 minutes.

### 1. Install CUDA Toolkit

Download and install from NVIDIA. **Important:** faster-whisper/ctranslate2 requires CUDA 12 runtime DLLs (`cublas64_12.dll`), so install CUDA Toolkit **12.x**, not the latest 13.x:

```powershell
# Universal — works on any Windows machine with an NVIDIA GPU
winget install Nvidia.CUDA --accept-package-agreements --accept-source-agreements
```

If winget installs CUDA 13.x and you get `cublas64_12.dll` errors, download the CUDA 12.x Toolkit directly from NVIDIA's archive instead:
https://developer.nvidia.com/cuda-12-x-archive

### 2. Verify CUDA runtime DLLs are present

After installation, confirm `cublas64_12.dll` exists somewhere on your system:

```powershell
Get-ChildItem -Path C:\\ -Filter 'cublas64_12.dll' -Recurse -ErrorAction SilentlyContinue | Select-Object FullName
```

Common locations:
- `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin\`
- `C:\Program Files\NVIDIA Corporation\CudaExtras\` (varies by install)

### 3. Add CUDA runtime directory to PATH

Add the directory containing `cublas64_12.dll` to your system PATH (replace `<path>` with the actual directory from step 2):

```powershell
# Permanent (Machine level)
[Environment]::SetEnvironmentVariable("PATH", $env:PATH + ";<path-to-cuda-bin>", [EnvironmentVariableTarget]::Machine)

# Current session only
$env:PATH = "<path-to-cuda-bin>;" + $env:PATH
```

### 4. Verify CUDA is accessible

```powershell
python3 -c "import ctranslate2; print('CUDA devices:', ctranslate2.get_cuda_device_count())"
```

Should print `CUDA devices: 1`.

### 5. Switch Whisper to large-v3 on CUDA

Edit `WhisperModel(...)` in `video_analyzer_mcp.py`:

```python
model = WhisperModel("large-v3", device="cuda", compute_type="float16")
```

Then restart any running transcription jobs.

### 6. Fall back to CPU

If CUDA isn't available, `base` on CPU is the default:

```python
model = WhisperModel("base", device="cpu", compute_type="int8")
```

---

## Register with Hermes

```cmd
hermes config set "mcp_servers.video-analyzer.command" "<path-to-python3>"
hermes config set "mcp_servers.video-analyzer.args" '["<path-to-video_analyzer_mcp.py"]'
hermes config set "mcp_servers.video-analyzer.enabled" true
```

## Home Assistant (HA server)

### 1. Mount the Windows share on your HA server

Mount the directory where camera clips will be saved:

```bash
sudo mkdir -p /mnt/reolink /mnt/tp-link
sudo mount -t cifs //<windows-host>/<reolink-share> /mnt/reolink -o username=<your-user>,vers=3.0
sudo mount -t cifs //<windows-host>/<tp-link-share> /mnt/tp-link -o username=<your-user>,vers=3.0
```

### 2. Add bind mounts to HA docker-compose

The HA container needs access to the CIFS mounts. Add to your HA service in `docker-compose.yaml`:

```yaml
volumes:
  - /path/to/your/homeassistant/config:/config
  - /etc/localtime:/etc/localtime:ro
  - /run/dbus:/run/dbus:ro
  - /mnt/reolink:/mnt/reolink:rw
  - /mnt/tp-link:/mnt/tp-link:rw
```

### 3. Add `allowlist_external_dirs` to `configuration.yaml`

HA blocks writing to external directories by default. Add under `homeassistant:`:

```yaml
homeassistant:
  allowlist_external_dirs:
    - /mnt/reolink
    - /mnt/tp-link
```

### 4. Copy automations from `ha_automation_template.yaml`

Copy the template contents into your HA `automations.yaml`, updating entity IDs to match your cameras:

**Critical YAML gotchas — these will silently break automations:**
- **Always quote `'on'`** in trigger `to` fields: `to: 'on'` — unquoted `on` is parsed as boolean `True` and the trigger will never fire
- **Give each automation a unique `id:`** field so it can be edited from the HA UI
- **Use list format** (`- alias: ...`) for multiple automations — duplicate top-level keys (`alias`, `trigger`, `action`, etc.) in flat YAML cause only the last entry to survive

Verify automations loaded in **Settings > Automations & Scenes**.

### TP-Link Tapo camera note

The TP-Link Tapo integration's `camera.live_view` entity does **not** support
`camera.record` (video-to-file). The automation triggers correctly on person
detection but `camera.record` silently produces no file.

**Two options for TP-Link:**

**A) Snapshot** — `camera.snapshot` saves a `.jpg` still image to `/mnt/tp-link/` on each person detection.

**B) FFmpeg RTSP video recording** — Record a 30-second `.mp4` from the camera's
RTSP stream instead:

1. In the Tapo app: Camera Settings → Privacy Mode → check if RTSP ONVIF is
   available (removed from some firmware versions; if missing, use snapshot instead).
   If available, enable it — this creates/sets a password for RTSP access.
2. Find the camera IP: Tapo app → Device Settings → Device Info → IP address.
3. RTSP URL format: `rtsp://admin:<password>@<camera-ip>:554/stream1` (main
   stream) or `/stream2` (lower-res sub stream).
4. Add a `shell_command` to HA `configuration.yaml`. Tapo cameras may stream
   audio as PCM A-law, which MP4 doesn't support — use `-an` to drop audio:

```yaml
shell_command:
  record_tp_link_ffmpeg: >
    ffmpeg -hide_banner -loglevel error -rtsp_transport tcp -i
    "rtsp://admin:<password>@<camera-ip>:554/stream1"
    -t 30 -an -c copy -f mp4 -y "/mnt/tp-link/{{ now().strftime('%Y-%m-%d_%H-%M-%S') }}_person.mp4"
```

5. Replace the `camera.snapshot` action in your TP-Link automation with a call
   to `shell_command.record_tp_link_ffmpeg` (see commented example in
   `ha_automation_template.yaml`).

### 5. Restart Home Assistant

```bash
docker restart homeassistant
```

## MCP Tools

| Tool | Description |
|------|-------------|
| `analyze_video(video_path, question, include_audio, mode)` | Analyze a single MP4 clip (vision model) |
| `check_clips_by_date(date, question, folder, include_audio, mode)` | Analyze all clips from a date (vision model) |
| `analyze_video_ocr(video_path, question, mode)` | Run EasyOCR on video frames to read text (e.g., license plates, signs) |

## Audio Transcription (Whisper)

When `include_audio=true`, `analyze_video` and `check_clips_by_date` extract audio
from the video clip and transcribe it with Whisper via `faster-whisper`.

### Model options

| Model | Size | Device | Est. speed per 2-min clip | Accuracy | Notes |
|-------|------|--------|--------------------------|----------|-------|
| `base` | ~150 MB | CPU | ~30-60 seconds | Good | Default. Multilingual (~99 languages). |
| `large-v3` | ~3 GB | CPU | ~10-20 minutes | Best | Multilingual. Slow on CPU — not recommended for batch jobs. |
| `large-v3` | ~3 GB | CUDA | ~10-30 seconds | Best | Requires CUDA toolkit (`cublas64_12.dll`) installed on Windows. Not currently available on this machine. |

To change the model, edit `WhisperModel(...)` in `video_analyzer_mcp.py`:
```python
model = WhisperModel("base", device="cpu", compute_type="int8")     # default
model = WhisperModel("large-v3", device="cpu", compute_type="int8") # slow, best accuracy
model = WhisperModel("large-v3", device="cuda", compute_type="float16") # fastest, needs CUDA toolkit
```

### Language and translation

Both MCP tools accept `language` and `translate` parameters:
- `language`: ISO code (e.g., `'en'`, `'es'`, `'fr'`) or `None` for auto-detect
- `translate`: If `true`, Whisper translates speech to English instead of transcribing in the original language

Transcripts are prefixed with the detected language, e.g. `[es] Hola mundo` or `[es] (translated) Hello world`.

### Example

```python
# Auto-detect language, transcribe in original language
result = await analyze_video("D:\\Reolink\\clip.mp4", "What was said?", include_audio=True)

# Force Spanish, translate to English
result = await analyze_video("D:\\Reolink\\clip.mp4", "What was said?",
    include_audio=True, language="es", translate=True)
```

### Batch transcription ETA

Transcribing 265 clips (~2 min each) with `base` on CPU takes approximately **2 hours**.
With `large-v3` on CUDA (requires CUDA toolkit install), approximately **45–130 minutes**.
Results are written to a single text file — one entry per video — not embedded in the video files.

### CLI usage (direct, no Hermes MCP)

The MCP server also supports a command-line interface for direct execution:

```cmd
# Analyze a single clip
python3 video_analyzer_mcp.py analyze --video "D:\Reolink\clip.mp4" --question "What happened?" --audio

# Check all clips from a date
python3 video_analyzer_mcp.py check --date 2026-12-18 --question "Who was at the door?" --folder "D:\Reolink" --audio --language en

# OCR analysis
python3 video_analyzer_mcp.py ocr --video "D:\Reolink\clip.mp4" --question "license plate"
```

### Batch transcription with resume

`transcribe_all.py` supports checkpoint/resume and optional subtitles:

```cmd
python3 transcribe_all.py --dir "D:\Backups\My Folder" --output "transcriptions.txt"
python3 transcribe_all.py --dir "..." --subtitles --resume-from checkpoints.json
```

Use `--model` and `--device` to override the Whisper model/device per run. The checkpoint file (`transcription_checkpoint.json`) tracks completed clips so a crash won't lose progress.

### Subtitles (soft, default)

Both `analyze_video` and `check_clips_by_date` accept a `subtitles` parameter. When `true`
and `include_audio` is true, Whisper generates soft subtitles (`.srt` file) alongside the
clip. Soft subtitles are a separate track — toggleable in most players — and do not
re-encode the video.

```python
# Generate soft subtitles (.srt) alongside analysis
result = await analyze_video("D:\\Backups\\clip.mp4", "What was said?",
    include_audio=True, subtitles=True)

# The result includes an ffmpeg command to mux the .srt into the MP4:
# ffmpeg -i input.mp4 -i input.srt -c copy -c:s mov_text -y output.subtitled.mp4
```

To hard-burn subtitles (permanently into frames, requires re-encode), use ffmpeg directly:
```bash
ffmpeg -i input.mp4 -vf "subtitles=input.srt" -y output_burned.mp4
```


## Security

All file paths are validated against `FOOTAGE_ALLOWED_ROOTS` in `video_analyzer_mcp.py` before access. Path traversal (`..`), symlinks outside allowed roots, and any path not under the configured footage directories are rejected. Edit `FOOTAGE_ALLOWED_ROOTS` when adding new camera directories.

## Testing

Run the test suite:

```cmd
python3 -m pytest tests/ -v
```

24 tests cover path validation, path traversal rejection, file-not-found,
native-video placeholder, ffmpeg failure handling, per-clip processing,
OCR question filtering, no-text-detected, and cleanup directory aggregation.

## Zero-Idle GPU

Ollama vision model uses `keep_alive: 0` by default, so the model unloads from VRAM immediately after each tool call. `ollama ps` returns empty when idle.

If you want the model to persist in GPU memory between calls (avoiding cold-start load time), set `keep_alive` to a positive value (e.g., `keep_alive: 1` keeps it for 1 minute; `-1` keeps it indefinitely). In `video_analyzer_mcp.py`, this is the `"keep_alive": 0` field in the `/api/chat` payload — change it to keep the model resident.
