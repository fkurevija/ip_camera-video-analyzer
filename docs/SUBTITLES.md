# Subtitles (soft, default)

Both `analyze_video` and `check_clips_by_date` accept a `subtitles` parameter. When `true` and `include_audio` is true, Whisper generates soft subtitles (`.srt` file) alongside the clip. Soft subtitles are a separate track — toggleable in most players — and do not re-encode the video.

## Generate soft subtitles

```python
# Generate soft subtitles (.srt) alongside analysis
result = await analyze_video("D:\\Backups\\clip.mp4", "What was said?",
    include_audio=True, subtitles=True)

# The result includes an ffmpeg command to mux the .srt into the MP4:
# ffmpeg -i input.mp4 -i input.srt -c copy -c:s mov_text -y output.subtitled.mp4
```

Or via CLI:

```cmd
python3 src/video_analyzer_mcp.py analyze --video "D:\Reolink\clip.mp4" --question "What was said?" --audio --subtitles --mux-subtitles
```

## Hard-burn subtitles (requires re-encode)

To permanently burn subtitles into frames, use ffmpeg directly:

```bash
ffmpeg -i input.mp4 -vf "subtitles=input.srt" -y output_burned.mp4
```

This re-encodes the video — slower and potentially lower quality.

## Batch subtitles

`src/transcribe_all.py` can generate `.srt` files alongside transcriptions:

```cmd
python3 src/transcribe_all.py --dir "D:\Backups\My Folder" --subtitles --output "transcriptions.txt"
```

Each `.srt` file appears next to its source video. The output prints ffmpeg mux commands for each.
