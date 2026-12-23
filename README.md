# IP Camera Video Analyzer

![CI](https://github.com/fkurevija/ip_camera-video-analyzer/actions/workflows/ci.yml/badge.svg)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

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
| [src/video_analyzer_mcp.py](src/video_analyzer_mcp.py) | FastMCP server with `analyze_video` and `check_clips_by_date` tools (also a CLI launcher) |
| [src/video_analyzer_helpers.py](src/video_analyzer_helpers.py) | Pure helpers: ffmpeg, audio/transcription, subtitles, OCR, Ollama, clip discovery |
| [src/video_analyzer_cli.py](src/video_analyzer_cli.py) | argparse CLI entry (`analyze`, `check`, `ocr`); no subcommand starts the MCP server |
| [ha_automation_template.yaml](ha_automation_template.yaml) | Home Assistant automation for recording clips on detection |
| [src/ftp_server.py](src/ftp_server.py) | FTPS server — camera upload path (optional) |
| [src/cleanup_footage.py](src/cleanup_footage.py) | Daily cleanup script (7-day retention, multi-directory) |
| [src/transcribe_all.py](src/transcribe_all.py) | Batch transcription CLI with checkpoint/resume |
| [scripts/run_transcribe.bat](scripts/run_transcribe.bat) | Windows batch wrapper with CUDA PATH setup |

## Documentation

| Document | Content |
|----------|---------|
| [docs/SETUP-CUDA.md](docs/SETUP-CUDA.md) | CUDA toolkit installation, PATH config, GPU verification, model switching |
| [docs/AUDIO-TRANSCRIPTION.md](docs/AUDIO-TRANSCRIPTION.md) | Whisper model options (base/large-v3, CPU/CUDA), language/translate, batch ETA |
| [docs/SUBTITLES.md](docs/SUBTITLES.md) | Soft vs hard subtitles, mux commands, SRT generation, batch subtitles |
| [docs/CLI.md](docs/CLI.md) | Direct CLI commands (`analyze`, `check`, `ocr`) and `src/transcribe_all.py` options |

## Prerequisites (Windows)

- Python 3.11+
- `ffmpeg` (auto-installed via winget if missing from PATH — Jellyfin's ffmpeg is never used)
- Ollama installed and running (`ollama serve` on port 11434)
- Vision model pulled: `ollama pull llava:7b` (~4 GB, fits on 8 GB RTX 3060 Ti)
- Python packages: [`mcp`, `fastmcp`, `faster-whisper`, `httpx`, `numpy`, `easyocr`](requirements.txt) (see `requirements.txt`)
- Home Assistant (external server, optional) — required if you want camera detection automations to record clips into the footage directory that the MCP server reads from. See [`ha_automation_template.yaml`](ha_automation_template.yaml) for the automation template.
- CUDA Toolkit 12.x (optional) — required for GPU acceleration with `large-v3` model. Requires `cublas64_12.dll` on PATH. See [`docs/SETUP-CUDA.md`](docs/SETUP-CUDA.md).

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
hermes config set "mcp_servers.video-analyzer.args" '["<path-to-repo>/src/video_analyzer_mcp.py"]'
hermes config set "mcp_servers.video-analyzer.enabled" true
```

## MCP Tools

| Tool | Description |
|------|-------------|
| `analyze_video(video_path, question, include_audio, mode)` | Analyze a single MP4 clip (vision model) |
| `check_clips_by_date(date, question, folder, include_audio, mode)` | Analyze all clips from a date (vision model) |
| `analyze_video_ocr(video_path, question, mode)` | Run EasyOCR on video frames to read text (e.g., license plates, signs) |

## Security

All file paths are validated against `FOOTAGE_ALLOWED_ROOTS` in `src/video_analyzer_mcp.py` before access. Path traversal (`..`), symlinks outside allowed roots, and any path not under the configured footage directories are rejected. Edit `FOOTAGE_ALLOWED_ROOTS` when adding new camera directories.

## Testing

Run the test suite:

```cmd
python3 -m pytest tests/ -v
```

24 tests cover path validation, path traversal rejection, file-not-found, native-video placeholder, ffmpeg failure handling, per-clip processing, OCR question filtering, no-text-detected, and cleanup directory aggregation.

## Zero-Idle GPU

Ollama vision model uses `keep_alive: 0` by default, so the model unloads from VRAM immediately after each tool call. `ollama ps` returns empty when idle.

If you want the model to persist in GPU memory between calls (avoiding cold-start load time), set `keep_alive` to a positive value (e.g., `keep_alive: 1` keeps it for 1 minute; `-1` keeps it indefinitely). In `src/video_analyzer_mcp.py`, this is the `"keep_alive": 0` field in the `/api/chat` payload — change it to keep the model resident.

## AI Disclosure

Portions of this codebase, documentation, or tests were generated or refactored with the assistance of AI tools (e.g. GitHub Copilot, Claude, ChatGPT). All AI-generated outputs have been reviewed, tested, and verified by human maintainers.
