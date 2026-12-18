# IP Camera Video Analyzer

On-demand video analysis for IP camera footage using local vision models via an MCP server. Zero idle GPU: models unload from VRAM immediately after each call.

## Architecture

```
IP Camera (any brand)
    └─ detects person/package/motion
    └─ camera.record → saves 30s .mp4 clip to CIFS mount
    └─ CIFS mount → Windows share → footage directory

MCP Server (Windows, Hermes)
    └─ FastMCP over stdio
    └─ ffmpeg extracts keyframes (fps=0.5, 720px, max 15 frames)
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

## Install Python Packages

```cmd
python3 -m pip install -r requirements.txt
```

## Start Ollama

```cmd
ollama serve
ollama pull llava:7b
```

## Register with Hermes

```cmd
hermes config set "mcp_servers.video-analyzer.command" "<path-to-python3>"
hermes config set "mcp_servers.video-analyzer.args" '["<path-to-video_analyzer_mcp.py"]'
hermes config set "mcp_servers.video-analyzer.enabled" true
```

## Home Assistant (HA server)

1. Mount the Windows share:
   ```bash
   sudo mkdir -p /mnt/footage
   sudo mount -t cifs //<windows-host>/<share-name> /mnt/footage -o username=<your-user>,vers=3.0
   ```

2. Copy `ha_automation_template.yaml` contents into your HA `automations.yaml`, updating entity IDs to match your camera.

3. Restart Home Assistant.

## MCP Tools

| Tool | Description |
|------|-------------|
|| `analyze_video(video_path, question, include_audio, mode)` | Analyze a single MP4 clip (vision model) |
|| `check_clips_by_date(date, question, folder, include_audio, mode)` | Analyze all clips from a date (vision model) |
|| `analyze_video_ocr(video_path, question, mode)` | Run EasyOCR on video frames to read text (e.g., license plates, signs) |

Both `analyze_video` tools use Tier 1 analysis (still frames + optional Whisper audio + Ollama vision) with `keep_alive: 0` for zero-idle VRAM.

The `analyze_video_ocr` tool runs EasyOCR on extracted frames — CPU-only, on-demand only. No EasyOCR resources are loaded unless you call this tool.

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

After each tool call, Ollama unloads the vision model from VRAM immediately. `ollama ps` returns empty when idle.
