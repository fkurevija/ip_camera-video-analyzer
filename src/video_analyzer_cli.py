#!/usr/bin/env python3
"""
Command-line entry point for the IP camera video analyzer.

Runs the same MCP tools as the server, with argparse subcommands:

    python3 src/video_analyzer_cli.py analyze --video clip.mp4 --question "..."
    python3 src/video_analyzer_cli.py check --date 2026-12-18 --question "..."
    python3 src/video_analyzer_cli.py ocr --video clip.mp4 --question "license plate"

With no subcommand the MCP server is started over stdio, matching the default
launch used by Hermes/other MCP clients.
"""

import argparse
import asyncio
import os
import tempfile
from typing import List, Optional

from video_analyzer_mcp import (
    analyze_video,
    analyze_video_ocr,
    check_clips_by_date,
    generate_subtitles,
    mcp,
    mux_subtitles,
    validate_path,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IP Camera Video Analyzer")
    sub = parser.add_subparsers(dest="command")

    # analyze_video subcommand
    ap = sub.add_parser("analyze", help="Analyze a single video file")
    ap.add_argument("--video", required=True, help="Path to MP4 file")
    ap.add_argument("--question", required=True, help="Question to answer")
    ap.add_argument("--audio", action="store_true", help="Include audio transcription")
    ap.add_argument("--language", default=None, help="Language code (e.g., 'es', 'fr')")
    ap.add_argument("--translate", action="store_true", help="Translate audio to English")
    ap.add_argument("--subtitles", action="store_true", help="Generate soft subtitles")
    ap.add_argument("--mux-subtitles", action="store_true", help="Mux subtitles into MP4")

    # check_clips_by_date subcommand
    ap2 = sub.add_parser("check", help="Analyze all clips from a date")
    ap2.add_argument("--date", required=True, help="Date in YYYY-MM-DD format")
    ap2.add_argument("--question", required=True, help="Question to answer")
    ap2.add_argument("--folder", default=r"D:\Reolink", help="Directory containing clips")
    ap2.add_argument("--audio", action="store_true", help="Include audio transcription")
    ap2.add_argument("--language", default=None, help="Language code")
    ap2.add_argument("--translate", action="store_true", help="Translate audio to English")
    ap2.add_argument("--subtitles", action="store_true", help="Generate soft subtitles")

    # OCR subcommand
    ap3 = sub.add_parser("ocr", help="OCR analysis of a video")
    ap3.add_argument("--video", required=True, help="Path to MP4 file")
    ap3.add_argument("--question", required=True, help="What text to look for")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command is None:
        # Default launch: FastMCP over stdio (same as the MCP server entry).
        mcp.run()
        return 0

    if args.command == "analyze":
        result = asyncio.run(
            analyze_video(
                video_path=args.video,
                question=args.question,
                include_audio=args.audio,
                language=args.language,
                translate=args.translate,
                subtitles=args.subtitles,
            )
        )
        print(result)
        if args.subtitles and args.mux_subtitles:
            # Re-run with auto-mux: extract subtitles and run ffmpeg
            with tempfile.TemporaryDirectory() as tmpdir:
                srt = os.path.join(tmpdir, "subs.srt")
                try:
                    video_path = validate_path(args.video, must_be_file=True)
                    r = generate_subtitles(video_path, srt, language=args.language, translate=args.translate)
                    if not r.startswith("Error:"):
                        out = mux_subtitles(video_path, srt)
                        print(f"\nMuxed: {out}")
                except Exception as e:
                    print(f"\nMux error: {e}")

    elif args.command == "check":
        result = asyncio.run(
            check_clips_by_date(
                date=args.date,
                question=args.question,
                folder=args.folder,
                include_audio=args.audio,
                language=args.language,
                translate=args.translate,
                subtitles=args.subtitles,
            )
        )
        print(result)

    elif args.command == "ocr":
        result = asyncio.run(
            analyze_video_ocr(
                video_path=args.video,
                question=args.question,
            )
        )
        print(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
