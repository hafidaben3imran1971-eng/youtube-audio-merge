#!/usr/bin/env python3
"""
extract_highlights.py

Finds the N loudest (most exciting) moments in a sports video based on
audio energy (crowd noise / commentator excitement), and cuts each one
into a short vertical (9:16) clip ready for YouTube Shorts.

Pure signal processing -- no AI API, no model download, no account
needed. Based on the well-known "cut around the loudest moments"
technique (Zulko, 2014, public domain), which correlates strongly with
goals and other key sports moments.

Usage:
    python3 extract_highlights.py \
        --input input.mp4 \
        --outdir output \
        --num-clips 2 \
        --before 6 --after 16 \
        --min-gap 45

Outputs: output/highlight_1.mp4, output/highlight_2.mp4, ...
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def get_duration(input_path: str) -> float:
    out = run([
        "ffprobe", "-v", "quiet", "-show_entries", "format=duration",
        "-of", "csv=p=0", input_path
    ]).stdout.decode().strip()
    return float(out)


def read_loudness_profile(input_path: str, window_sec: float = 1.0, sr: int = 16000) -> np.ndarray:
    """
    Decode the audio track to mono 16kHz PCM via ffmpeg and compute the
    RMS energy of each `window_sec` window. Returns an array where
    index i is the RMS energy of second [i, i+window_sec).
    """
    cmd = [
        "ffmpeg", "-v", "error", "-i", input_path,
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    raw = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
    if raw.size == 0:
        raise RuntimeError("Could not read any audio samples from the input video.")

    win = int(sr * window_sec)
    n_windows = max(1, raw.size // win)
    trimmed = raw[: n_windows * win]
    chunks = trimmed.reshape(n_windows, win)
    rms = np.sqrt(np.mean(chunks.astype(np.float64) ** 2, axis=1))
    return rms


def smooth(x: np.ndarray, radius: int = 2) -> np.ndarray:
    if radius <= 0:
        return x
    kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
    return np.convolve(x, kernel, mode="same")


def pick_peaks(rms: np.ndarray, num_clips: int, min_gap_sec: int, edge_guard: int = 3) -> list:
    """
    Pick the `num_clips` loudest, non-overlapping seconds, each at least
    `min_gap_sec` apart, ignoring the first/last `edge_guard` seconds.
    """
    smoothed = smooth(rms, radius=2)
    order = np.argsort(smoothed)[::-1]  # loudest first
    chosen = []
    n = len(smoothed)
    for idx in order:
        t = int(idx)
        if t < edge_guard or t > n - edge_guard:
            continue
        if any(abs(t - c) < min_gap_sec for c in chosen):
            continue
        chosen.append(t)
        if len(chosen) >= num_clips:
            break
    chosen.sort()
    return chosen


def cut_clip(input_path: str, start: float, end: float, out_path: str, vertical: bool, width: int, height: int):
    """
    Cut [start, end) from input_path into out_path. If `vertical`, pad
    the (likely 16:9) footage into a 9:16 frame with a blurred,
    zoomed copy of itself as the background -- a safe, professional
    look that never crops out the ball/action, unlike a blind center-crop.
    """
    duration = end - start
    if vertical:
        # Foreground: original video, fit to the output width.
        # Background: same video, scaled+cropped to fill the frame, blurred.
        vf = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},gblur=sigma=20[bg2];"
            f"[fg]scale={width}:-2:force_original_aspect_ratio=decrease[fg2];"
            f"[bg2][fg2]overlay=(W-w)/2:(H-h)/2,format=yuv420p"
        )
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start:.2f}", "-i", input_path, "-t", f"{duration:.2f}",
            "-filter_complex", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k",
            out_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start:.2f}", "-i", input_path, "-t", f"{duration:.2f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k",
            out_path,
        ]
    run(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Source video file")
    ap.add_argument("--outdir", default="output", help="Where to write clip files")
    ap.add_argument("--num-clips", type=int, default=2)
    ap.add_argument("--before", type=float, default=6.0, help="Seconds to include before the peak")
    ap.add_argument("--after", type=float, default=16.0, help="Seconds to include after the peak")
    ap.add_argument("--min-gap", type=int, default=45, help="Minimum seconds between two chosen peaks")
    ap.add_argument("--vertical", action="store_true", default=True)
    ap.add_argument("--no-vertical", dest="vertical", action="store_false")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--manifest", default=None, help="Optional path to write a JSON manifest of produced clips")
    args = ap.parse_args()

    input_path = args.input
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    duration = get_duration(input_path)
    print(f"Source duration: {duration:.1f}s")

    rms = read_loudness_profile(input_path)
    print(f"Computed loudness profile over {len(rms)} one-second windows")

    peaks = pick_peaks(rms, num_clips=args.num_clips, min_gap_sec=args.min_gap)
    if not peaks:
        print("No usable peaks found (video may be silent or too short).", file=sys.stderr)
        sys.exit(1)
    print(f"Chosen peak seconds: {peaks}")

    manifest = []
    for i, peak in enumerate(peaks, start=1):
        start = max(0.0, peak - args.before)
        end = min(duration, peak + args.after)
        out_path = str(outdir / f"highlight_{i}.mp4")
        print(f"Clip {i}: {start:.1f}s - {end:.1f}s -> {out_path}")
        cut_clip(input_path, start, end, out_path, args.vertical, args.width, args.height)
        manifest.append({
            "index": i,
            "peak_time": peak,
            "start": start,
            "end": end,
            "path": out_path,
        })

    if args.manifest:
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    print(f"Done. Produced {len(manifest)} clip(s).")


if __name__ == "__main__":
    main()
