#!/usr/bin/env python3
"""Batch-transcribe audio from all videos in a directory.

Usage:
    python3 transcribe_all.py --dir "D:\\Backups\\My Folder" --output "transcriptions.txt"
    python3 transcribe_all.py --dir "..." --subtitles --resume-from checkpoints.json

Without --resume-from, starts fresh. With it, skips clips already in the checkpoint.
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from video_analyzer_mcp import extract_audio, transcribe_audio, generate_subtitles, validate_path


def main():
    parser = argparse.ArgumentParser(description="Batch-transcribe video audio")
    parser.add_argument("--dir", required=True, help="Directory containing video files")
    parser.add_argument("--output", default="transcriptions.txt",
                        help="Output text file (default: transcriptions.txt)")
    parser.add_argument("--subtitles", action="store_true",
                        help="Also generate .srt subtitle files alongside each video")
    parser.add_argument("--resume-from", default=None,
                        help="Checkpoint JSON file to resume from")
    parser.add_argument("--language", default=None,
                        help="Force language code (e.g., 'en', 'es')")
    parser.add_argument("--translate", action="store_true",
                        help="Translate audio to English instead of transcribing")
    parser.add_argument("--model", default=None,
                        help="Override Whisper model (e.g., 'base', 'large-v3')")
    parser.add_argument("--device", default=None,
                        help="Override device: 'cpu' or 'cuda'")
    parser.add_argument("--extensions", default=".mp4,.avi,.mkv,.mov,.wmv",
                        help="Comma-separated video extensions")
    args = parser.parse_args()

    # Validate the directory
    try:
        target_dir = validate_path(args.dir)
    except ValueError as e:
        print(f"Validation error: {e}")
        sys.exit(1)

    # Load checkpoint
    checkpoint = {}
    if args.resume_from and os.path.exists(args.resume_from):
        with open(args.resume_from, 'r') as f:
            checkpoint = json.load(f)
        print(f"Resuming from checkpoint ({len(checkpoint)} clips done)")

    # Find video files
    extensions = tuple(e.strip() for e in args.extensions.split(','))
    videos = sorted([
        f for f in os.listdir(target_dir)
        if f.lower().endswith(extensions)
    ])

    print(f"Found {len(videos)} video files in {target_dir}")

    # Optionally override model/device for this run
    model_override = {}
    if args.model:
        model_override["model"] = args.model
    if args.device:
        model_override["device"] = args.device

    results = []
    srt_files = []

    for i, video_name in enumerate(videos, 1):
        # Check checkpoint
        if video_name in checkpoint:
            print(f"[{i}/{len(videos)}] SKIP (done): {video_name}", flush=True)
            results.append(f"=== {video_name} ===\n{checkpoint[video_name]['text']}\n")
            if args.subtitles and checkpoint[video_name].get("srt"):
                srt_files.append(checkpoint[video_name]["srt"])
            continue

        video_path = os.path.join(target_dir, video_name)
        print(f"[{i}/{len(videos)}] Transcribing audio: {video_name}", flush=True)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                wav_path = extract_audio(video_path, tmpdir)
                if wav_path is None:
                    transcript = "[No audio stream]"
                else:
                    transcript = transcribe_audio(wav_path, language=args.language,
                                                  translate=args.translate)

            result_entry = {"text": transcript, "srt": None}

            # Generate subtitles if requested
            if args.subtitles:
                srt_path = str(Path(video_path).with_suffix(".srt"))
                srt_result = generate_subtitles(video_path, srt_path,
                                                language=args.language,
                                                translate=args.translate)
                if not srt_result.startswith("Error:"):
                    result_entry["srt"] = srt_path
                    srt_files.append(srt_path)
                else:
                    print(f"  -> Subtitle error: {srt_result}", flush=True)

            results.append(f"=== {video_name} ===\n{transcript}\n")
            checkpoint[video_name] = result_entry

            # Save checkpoint after each clip for resume capability
            checkpoint_file = args.resume_from or "transcription_checkpoint.json"
            with open(checkpoint_file, 'w') as f:
                json.dump(checkpoint, f, indent=2)

            print(f"  -> {transcript[:200]}...", flush=True)

        except Exception as e:
            results.append(f"=== {video_name} ===\nERROR: {e}\n")
            checkpoint[video_name] = {"text": f"ERROR: {e}", "srt": None}
            print(f"  -> ERROR: {e}", flush=True)

    # Write final output
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write('\n'.join(results))

    print(f"\nDONE. Transcriptions saved to {args.output}")
    if srt_files:
        print(f"Soft subtitles saved: {len(srt_files)} .srt files")

    # Print mux commands if subtitles were generated
    if srt_files:
        print("\nMux commands to embed subtitles into MP4:")
        for srt in srt_files:
            mp4 = srt.replace(".srt", ".mp4")
            muxed = srt.replace(".srt", ".subtitled.mp4")
            print(f"  ffmpeg -i \"{mp4}\" -i \"{srt}\" -c copy -c:s mov_text -y \"{muxed}\"")


if __name__ == "__main__":
    main()
