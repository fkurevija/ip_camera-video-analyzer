---
name: on-demand-video-analysis
description: "Set up on-demand video analysis via MCP server."
version: 1.3.0
author: Hermes Agent
license: MIT
platforms: [windows]
metadata:
  hermes:
    tags: [video, analysis, mcp, ollama, vision, ffmpeg, home-assistant]
    related_skills: []
---

# On-Demand Video Analysis

Set up on-demand video analysis infrastructure for IP camera footage using local
vision models via an MCP server. Zero idle GPU: models unload from VRAM immediately
after each call.

## When to use this skill

- "Set up on-demand video analysis for my security camera clips"
- "Analyze security camera footage with a local vision model"
- "Create an MCP server for video analysis with Ollama"
- "Transcribe audio from camera clips with Whisper"
- "Build a Home Assistant + MCP video analysis pipeline"

## Prerequisites

- Python 3.11+ on Windows
- ffmpeg (auto-installed via winget if missing from PATH — Jellyfin's ffmpeg is never used)
- Ollama installed and running (`ollama serve`)
- A vision model pulled (e.g., `llava:7b`, ~4GB VRAM; fits on 8GB RTX 3060 Ti)
- Python packages: `mcp`, `fastmcp`, `faster-whisper`, `httpx`, `numpy`, `easyocr`, `pytest` (see `requirements.txt`)

## Procedure

### 1. Install and start Ollama

Download `OllamaSetup.exe` from ollama.com or extract `ollama-windows-amd64.zip`.
Run `ollama serve` in the background. Verify: `ollama list` returns empty model list.

### 2. Pull a vision model

```cmd
ollama pull llava:7b
```

Choose based on VRAM: `llava:7b` (~4GB) fits on 8GB cards. Larger models need more.

### 3. Set up shared storage between media-of-moria and analysis machine

Create an SMB share on the Windows analysis machine and mount it via CIFS on media-of-moria. Home Assistant writes clips directly to this share; the MCP server reads them locally. FTPS on the camera can remain disabled — clips flow through HA instead.

- **Windows (elevated PowerShell, Run as Administrator):**
  ```powershell
  New-SmbShare -Name <share-name> -Path '<windows-path>' -FullAccess '<username>' -Force
  ```
- **Linux (root on media server):**
  ```bash
  sudo mount -t cifs //<windows-ip>/<share-name> /mnt/<mount-point> -o username=<username>,vers=3.0,rw,file_mode=0777,dir_mode=0777
  ```
  To persist across reboots, add to `/etc/fstab`:
  ```bash
  //<windows-ip>/<share-name> /mnt/<mount-point> cifs username=<username>,vers=3.0,_netdev 0 0
  ```

### 4. Create the FastMCP server script

Use `FastMCP` over stdio so the server runs only when called and exits cleanly.
Expose three tools:

- `analyze_video(video_path, question, include_audio, mode)` — single clip vision analysis
- `check_clips_by_date(date, question, folder, include_audio, mode)` — all clips for a date vision analysis
- `analyze_video_ocr(video_path, question, mode)` — run EasyOCR on video frames to read text (e.g., license plates, signs)

**Security:** Path validation via `FOOTAGE_ALLOWED_ROOTS` — rejects path traversal, symlinks outside allowed roots, and any path not under configured footage directories. `validate_path()` runs before any file access on all three MCP tools.

**Frame extraction (ffmpeg):**
- `fps=0.5`, scale to 720px wide, cap at ~6 frames (kept under Ollama's 4096 token context limit)
- Output as JPEG to a temp directory (`tempfile.TemporaryDirectory`)
- ffmpeg is auto-installed via winget if missing from PATH

**Audio extraction (optional, ffmpeg):**
- 16 kHz mono WAV, then `faster-whisper` with `int8` quantization on CPU

**Ollama vision call:**
- POST to `http://localhost:11434/api/chat`
- Pass frames as base64 in the `images` array field (NOT as content blocks with
  `image_url` — Ollama's Go struct rejects that shape)
- Set `keep_alive: 0` so the model unloads from VRAM immediately after response
- Set `stream: False`
- Set `options.num_ctx` to 8192 for multi-frame context
- MAX_FRAMES capped at 6 to stay under the default 4096 token context limit

**EasyOCR call (text reading):**
- Extract frames via ffmpeg
- Run EasyOCR on each frame (CPU-only)
- `question` parameter filters detected text to matches only
- Returns detected text with confidence scores and bounding boxes

### 5. Register with Hermes

```cmd
hermes config set "mcp_servers.video-analyzer.command" "<python-path>"
hermes config set "mcp_servers.video-analyzer.args" '["<script-path>"]'
hermes config set "mcp_servers.video-analyzer.enabled" true
```

Verify: `hermes config get "mcp_servers.video-analyzer"` shows command, args, enabled.

### 6. Home Assistant automation (media-of-moria)

Create automations on media-of-moria (192.168.2.76) that trigger on each camera's
detection sensor and call `camera.record` to save timestamped clips:

**Discover entity IDs:**
```bash
python3 -c "import json; data=json.load(open('<ha-config-dir>/.storage/core.entity_registry')); [print(e['entity_id'], '|', e.get('original_name','')) for e in data['data']['entities'] if '<camera-name>' in e['entity_id'].lower()]"
```

**Per-camera automation:** One automation per camera, each saving to its own mounted directory.

- Filename pattern: `{{ now().strftime('%Y-%m-%d_%H-%M-%S') }}_person.mp4`
- Duration: 30 seconds
- Save to a directory accessible from the MCP server machine

**Trigger type varies by integration:** Reolink uses `binary_sensor.*_person` with `to: "on"`; TP-Link uses `switch.*_person_detection` with `to: "on"`. Check the entity registry before writing the trigger.

**Multiple cameras:** Create one automation per camera, each saving to its own mounted directory. Mount each CIFS share at a distinct path (e.g. `/mnt/reolink`, `/mnt/tp-link`).

## Pitfalls

| Problem | Cause | Fix |
|---------|-------|-----|
| Ollama `json: cannot unmarshal array into Go struct field ChatRequest.messages of type string` | Images passed as content blocks with `image_url` | Pass images as base64 in `images` array field |
| SMB share creation denied | `net share` / `New-SmbShare` needs administrator on Windows | Run PowerShell as Administrator |
| CIFS mount fails | Older SMB dialect defaults | Always specify `vers=3.0` for modern Windows SMB |
| CIFS mount read-only | Mount lacks write permissions; HA `camera.record` gets permission denied | Add `rw,file_mode=0777,dir_mode=0777` to mount options |
| Ollama keeps model in VRAM 5 minutes after call | `keep_alive` not set | Always pass `"keep_alive": 0` in `/api/chat` payload |
| `ModuleNotFoundError: No module named 'faster_whisper'` | Package not installed | `python3 -m pip install faster-whisper` |
| `ffmpeg` not found | Not on PATH | `winget install ffmpeg`, then restart terminal; MCP server installs automatically on first run if missing |
| Task Scheduler `Last Result: -2147024894` | `python3` not in Task Scheduler PATH | Use full path to `python3.exe` in `/TR` argument |
| `ollama pull` fails with "requires a newer version" | Old Ollama binary | Download latest from ollama.com |
| `llava:7b` OOMs on 8GB card | Other GPU processes using VRAM | Close other GPU apps; `llava:7b` needs ~4GB VRAM |
|| Home Assistant automations not loading | Duplicate YAML keys (same `alias`, `trigger`, `action` for multiple automations in flat structure) — only the last entry survives | Use list format (`- alias: ...`) with unique `id:` for each automation |
|| Automation trigger never fires | `to: on` unquoted — YAML parses `on` as boolean `True`, not the string `"on"` | Always quote: `to: 'on'` |
|| HA can't write clips to mounted directory | `allowlist_external_dirs` not configured under `homeassistant:` in `configuration.yaml` | Add `homeassistant.allowlist_external_dirs` with mount paths |
|| HA container can't see CIFS mounts | Docker container lacks bind mounts for the CIFS mount paths | Add volume mounts: `- /mnt/reolink:/mnt/reolink:rw` etc. |
|| Automation not editable from UI | Missing `id:` field on automation | Add unique `id:` to each automation |
|| HA 2026.12 automations not loading | Missing `default_config:` in `configuration.yaml` | Include `default_config:` at top of `configuration.yaml` |
|| `av` v19 / `faster-whisper` v1.2.1 audio decode fails | `av.open()` removed `metadata_errors` param used by faster-whisper's `decode_audio()` | Read WAV via stdlib `wave` module, convert to mono float32 numpy array, pass array (not file path) to `model.transcribe()` |
| `check_clips_by_date` finds no clips | Camera filenames often use compact `YYYYMMDD` format (e.g. `Camera_00_20261217192801.mp4`), not `YYYY-MM-DD` | `find_clip_files()` converts `YYYY-MM-DD` to `YYYYMMDD` for substring matching in filenames |
| Multiple cameras need separate mounts | Each camera writes to its own directory; mount each CIFS share separately | Mount each share at a distinct path (e.g. `/mnt/reolink`, `/mnt/tp-link`) and create one automation per camera |
| TP-Link camera trigger type | TP-Link integration exposes detection as `switch.*_person_detection` (not `binary_sensor`) with `to: "on"` | Use `switch.*_person_detection` with `to: "on"` for TP-Link; `binary_sensor.*_person` with `to: "on"` for other integrations |
| TP-Link `camera.record` unsupported | TP-Link Tapo `camera.live_view` entity does not support `camera.record` (video-to-file). Automation triggers but saves no file. | Use `camera.snapshot` (`.jpg`) instead, or FFmpeg RTSP recording via `shell_command` (see `ha_automation_template.yaml` for dummy RTSP URL example) |
| Home Assistant entity IDs unknown | Camera and sensor entity IDs not visible in UI names | Query `.storage/core.entity_registry` on the HA server to list exact `entity_id` values |
| EasyOCR first-call downloads model weights (~100MB+) | First OCR call takes several minutes to download detection/recognition models | Subsequent calls are fast; plan for first-call latency |
| OCR must run inside `tempfile.TemporaryDirectory()` block | Frames are deleted when block exits; OCR after block exits always fails | Keep OCR loop inside the `with` block |
| `check_clips_by_date` frame bleed across clips | One shared tmpdir across all clips; stale frames from earlier clips contaminate later ones | Use a fresh `TemporaryDirectory` per clip |
| `validate_path()` must run before `os.path.isfile()` | `isfile` check on an out-of-root path returns False before validation can reject it | Validate path first, then check file existence |
| ffmpeg import-time failure | `FFMPEG_BIN` set at module load via `ensure_ffmpeg()` | Use lazy `get_ffmpeg()` called on first ffmpeg invocation; `ensure_ffmpeg()` only runs when needed |

## Testing

Run the test suite:

```cmd
python3 -m pytest tests/ -v
```

24 tests cover: path validation, path traversal rejection, file-not-found,
native-video placeholder, ffmpeg failure handling, per-clip processing,
OCR question filtering, no-text-detected, and cleanup directory aggregation.

## References

- `references/vision-models.md` — vision model selection by VRAM, size, and capability
- `references/smb-cifs-setup.md` — Windows SMB share + Linux CIFS mount setup for cross-machine clip storage
- `ha_automation_template.yaml` — Home Assistant camera recording automation template (repo root)
- `scripts/cleanup-footage.py` — Daily cleanup script to delete clips older than retention window (default 7 days)
- `scripts/video_analyzer_mcp.py` — FastMCP server for on-demand video analysis: ffmpeg frame extraction (auto-installs via winget if missing), optional Whisper audio transcription, Ollama vision analysis with `keep_alive: 0` and `num_ctx: 8192`, EasyOCR text reading, path validation via `FOOTAGE_ALLOWED_ROOTS`
- `tests/test_video_analyzer.py` — pytest suite for all 3 MCP tools + path validation
- `tests/test_cleanup_footage.py` — pytest suite for cleanup logic (old/new file deletion, error counting, multi-dir aggregation)
- `requirements.txt` — Pinned deps: mcp, fastmcp, faster-whisper, httpx, numpy, easyocr, pytest
- `.gitignore` — Excludes `*.crt`, `*.key`, `__pycache__`, `*.log`, `.pytest_cache`

## Cleanup (scheduled task)

Schedule `scripts/cleanup-footage.py` via Windows Task Scheduler:

- Daily at 2:00 AM
- Full path to `python3.exe` in `/TR` argument (Task Scheduler lacks `python3` in PATH)
- 7-day retention deletes files older than `RETENTION_DAYS` from all directories listed in `FOOTAGE_DIRS`
- Task name: `Footage Cleanup`
- Edit `FOOTAGE_DIRS` in the script when adding new camera directories
- Edit `FOOTAGE_ALLOWED_ROOTS` in `video_analyzer_mcp.py` when adding new camera directories (path validation allowlist)
- `get_ffmpeg()` resolves ffmpeg lazily on first invocation; `ensure_ffmpeg()` installs via winget if not on PATH — never fall back to Jellyfin's ffmpeg

