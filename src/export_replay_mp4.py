"""Convert a visualization HTML replay to MP4 without rerunning the model."""

import argparse
import base64
import json
import re
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("runs/ppo_seed0/ppo_stay_replay.html"))
    parser.add_argument("--output", type=Path,
                        default=Path("runs/ppo_seed0/ppo_stay.mp4"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.output.suffix.lower() != ".mp4":
        parser.error("Output must have a .mp4 extension")
    text = args.input.read_text(encoding="utf-8")
    match = re.search(r"const frames=(\[.*?\]),initialFps=(\d+),", text)
    if match is None:
        parser.error("Input is not an HTML replay produced by visualize_ppo_stay")
    frames = json.loads(match.group(1))
    fps = int(match.group(2))
    if not frames or fps <= 0:
        parser.error("Replay must contain frames and a positive frame rate")

    def decode(encoded):
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8),
                             cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Replay contains an invalid PNG frame")
        return frame

    height, width = decode(frames[0]).shape[:2]
    if height % 2 or width % 2:
        parser.error("Video dimensions must be even")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not initialize the MP4 video encoder")
    try:
        for encoded in frames:
            frame = decode(encoded)
            if frame.shape[:2] != (height, width):
                raise ValueError("Replay frame dimensions differ")
            writer.write(frame)
    finally:
        writer.release()

    capture = cv2.VideoCapture(str(args.output))
    decoded_frames = 0
    try:
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            decoded_frames += 1
    finally:
        capture.release()
    if decoded_frames != len(frames) or not np.isclose(actual_fps, fps):
        raise RuntimeError("MP4 verification failed: frame count or frame rate differs")
    print(f"Saved {args.output.resolve()}")
    print(f"Verified: {decoded_frames} frames, {fps} fps, "
          f"{width}x{height}, {decoded_frames / fps:.1f} seconds")


if __name__ == "__main__":
    main()
