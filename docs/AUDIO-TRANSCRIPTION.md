# Audio Transcription (Whisper)

When `include_audio=true`, `analyze_video` and `check_clips_by_date` extract audio from the video clip and transcribe it with Whisper via `faster-whisper`.

## Model options

| Model | Size | Device | Est. speed per 2-min clip | Accuracy | Notes |
|-------|------|--------|--------------------------|----------|-------|
| `base` | ~150 MB | CPU | ~30-60 seconds | Good | Default. Multilingual (~99 languages). |
| `large-v3` | ~3 GB | CPU | ~10-20 minutes | Best | Multilingual. Slow on CPU — not recommended for batch jobs. |
| `large-v3` | ~3 GB | CUDA | ~10-30 seconds | Best | Requires CUDA toolkit (`cublas64_12.dll`) installed on Windows. See `SETUP-CUDA.md`. |

To change the model, edit `WhisperModel(...)` in `src/video_analyzer_mcp.py`:

```python
model = WhisperModel("base", device="cpu", compute_type="int8")  # default
model = WhisperModel("large-v3", device="cpu", compute_type="int8")  # slow, best accuracy
model = WhisperModel("large-v3", device="cuda", compute_type="float16")  # fastest, needs CUDA toolkit
```

## Language and translation

Both MCP tools accept `language` and `translate` parameters:

- `language`: ISO code (e.g., `'en'`, `'es'`, `'fr'`) or `None` for auto-detect
- `translate`: If `true`, Whisper translates speech to English instead of transcribing in the original language

Transcripts are prefixed with the detected language, e.g. `[es] Hola mundo` or `[es] (translated) Hello world`.

## Example

```python
# Auto-detect language, transcribe in original language
result = await analyze_video("D:\\Reolink\\clip.mp4", "What was said?", include_audio=True)

# Force Spanish, translate to English
result = await analyze_video(
    "D:\\Reolink\\clip.mp4", "What was said?", include_audio=True, language="es", translate=True
)
```

## Batch transcription ETA

Transcribing 265 clips (~2 min each) with `base` on CPU takes approximately **2 hours**.
With `large-v3` on CUDA (requires CUDA toolkit install), approximately **45–130 minutes**.
Results are written to a single text file — one entry per video — not embedded in the video files.
