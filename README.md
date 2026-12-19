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
  - /home/fkurevija/DockerData/home-management/homeassistant:/config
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

### 5. Restart Home Assistant

```bash
docker restart homeassistant
```

Verify automations loaded in **Settings > Automations & Scenes**.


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
