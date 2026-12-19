# CLI usage (direct, no Hermes MCP)

The CLI entry point (`src/video_analyzer_cli.py`) exposes the same tools as direct commands; `src/video_analyzer_mcp.py` also works as a launcher:

```cmd
# Analyze a single clip
python3 src/video_analyzer_cli.py analyze --video "D:\Reolink\clip.mp4" --question "What happened?" --audio

# Check all clips from a date
python3 src/video_analyzer_cli.py check --date 2026-12-18 --question "Who was at the door?" --folder "D:\Reolink" --audio --language en

# OCR analysis
python3 src/video_analyzer_cli.py ocr --video "D:\Reolink\clip.mp4" --question "license plate"
```

## Batch transcription with resume

`src/transcribe_all.py` supports checkpoint/resume and optional subtitles:

```cmd
python3 src/transcribe_all.py --dir "D:\Backups\My Folder" --output "transcriptions.txt"
python3 src/transcribe_all.py --dir "..." --subtitles --resume-from checkpoints.json
```

Use `--model` and `--device` to override the Whisper model/device per run. The checkpoint file (`transcription_checkpoint.json`) tracks completed clips so a crash won't lose progress.

## Options

`src/transcribe_all.py` flags:

- `--dir` (required): directory containing video files
- `--output`: output text file (default: `transcriptions.txt`)
- `--subtitles`: also generate `.srt` subtitle files alongside each video
- `--resume-from`: checkpoint JSON to resume from
- `--language`: force language code (e.g., `'en'`, `'es'`)
- `--translate`: translate audio to English instead of transcribing
- `--model`: override Whisper model (e.g., `'base'`, `'large-v3'`)
- `--device`: override device — `'cpu'` or `'cuda'`
- `--extensions`: comma-separated extensions (default: `.mp4,.avi,.mkv,.mov,.wmv`)
