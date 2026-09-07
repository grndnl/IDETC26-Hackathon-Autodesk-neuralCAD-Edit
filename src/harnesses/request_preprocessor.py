#!/usr/bin/env python3

"""Deterministic request compression for neuralCAD-Edit.

The baseline sends a uniformly sampled video on every model iteration.  This
module instead selects a small set of semantically timed and visually novel
frames, writes a labelled contact sheet, and emits a compact transcript/event
manifest that can be reused across iterations and providers.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


DEICTIC_WORDS = {
    "this",
    "that",
    "these",
    "those",
    "here",
    "there",
    "shown",
    "drawing",
    "sketch",
    "shape",
}


@dataclass(frozen=True)
class Cue:
    timestamp: float
    score: float
    reason: str


def parse_jsonish(value: Any, fallback: Any) -> Any:
    if value is None or value == "":
        return fallback
    if isinstance(value, (dict, list)):
        return value
    text = str(value)
    try:
        parsed = json.loads(text)
        return fallback if parsed is None else parsed
    except (json.JSONDecodeError, TypeError):
        pass
    try:
        import ast

        parsed = ast.literal_eval(text)
        return fallback if parsed is None else parsed
    except (SyntaxError, ValueError, TypeError):
        return fallback


def clean_transcript(transcript_value: Any, request_text: str = "") -> dict[str, Any]:
    transcript = parse_jsonish(transcript_value, {})
    segments = transcript.get("segments", []) if isinstance(transcript, dict) else []
    words = transcript.get("word_segments", []) if isinstance(transcript, dict) else []
    if segments:
        text = " ".join(str(segment.get("text", "")).strip() for segment in segments).strip()
    else:
        text = str(request_text or "").strip()
    return {
        "text": text,
        "segments": [
            {
                "start": round(float(segment.get("start", 0.0)), 3),
                "end": round(float(segment.get("end", 0.0)), 3),
                "text": str(segment.get("text", "")).strip(),
            }
            for segment in segments
        ],
        "words": words,
    }


def semantic_cues(transcript: dict[str, Any], events_value: Any) -> list[Cue]:
    cues: list[Cue] = []
    for word in transcript.get("words", []):
        token = re.sub(r"[^a-z]", "", str(word.get("word", "")).lower())
        if token in DEICTIC_WORDS:
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            cues.append(Cue((start + end) / 2.0, 10.0, f"speech:{token}"))

    events = parse_jsonish(events_value, [])
    for event in events if isinstance(events, list) else []:
        timestamp = event.get("timestamp_relative_to_vid_start")
        if not isinstance(timestamp, (int, float)):
            continue
        event_name = str(event.get("event", "event"))
        command = str(event.get("commandName") or event.get("commandId") or "")
        if event_name == "activeSelectionChanged":
            score = 11.0
        elif re.search(r"draw|sketch|line|circle|rectangle|spline", command, re.IGNORECASE):
            score = 9.0
        elif re.search(r"orbit|pan|zoom", command, re.IGNORECASE):
            score = 4.0
        else:
            score = 6.0
        cues.append(Cue(float(timestamp), score, f"event:{event_name}:{command}"))
    return cues


def _cluster_cues(cues: Iterable[Cue], duration: float, separation: float = 0.45) -> list[Cue]:
    bounded = [
        Cue(min(max(cue.timestamp, 0.0), max(duration - 0.05, 0.0)), cue.score, cue.reason)
        for cue in cues
        if math.isfinite(cue.timestamp)
    ]
    selected: list[Cue] = []
    for cue in sorted(bounded, key=lambda item: (-item.score, item.timestamp)):
        if all(abs(cue.timestamp - prior.timestamp) >= separation for prior in selected):
            selected.append(cue)
    return sorted(selected, key=lambda item: item.timestamp)


def _video_info(video_path: Path) -> tuple[float, float, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if fps <= 0 or frame_count <= 0:
        raise ValueError(f"Video has invalid FPS/frame count: {video_path}")
    return frame_count / fps, fps, frame_count


def visual_novelty_cues(video_path: Path, sample_fps: float = 1.5) -> list[Cue]:
    duration, fps, _ = _video_info(video_path)
    capture = cv2.VideoCapture(str(video_path))
    step = max(int(round(fps / sample_fps)), 1)
    prior: np.ndarray | None = None
    rows: list[Cue] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (192, 108), interpolation=cv2.INTER_AREA)
            edges = cv2.Canny(gray, 60, 140)
            if prior is not None:
                difference = float(np.mean(cv2.absdiff(edges, prior))) / 255.0
                timestamp = index / fps
                rows.append(Cue(timestamp, difference, "visual-change"))
            prior = edges
        index += 1
    capture.release()
    # Robustly normalize across each video so camera motion cannot dominate the
    # absolute score scale.
    if not rows:
        return []
    scores = np.array([row.score for row in rows], dtype=np.float64)
    median_score = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median_score))) or 1e-6
    return [
        Cue(row.timestamp, max(0.0, (row.score - median_score) / mad), row.reason)
        for row in rows
    ]


def select_timestamps(
    duration: float,
    semantic: list[Cue],
    novelty: list[Cue],
    max_frames: int = 8,
) -> list[Cue]:
    if max_frames <= 0:
        return []
    selected: list[Cue] = []

    def add(cue: Cue, separation: float = 0.45) -> bool:
        timestamp = min(max(cue.timestamp, 0.0), max(duration - 0.05, 0.0))
        candidate = Cue(timestamp, cue.score, cue.reason)
        if any(abs(candidate.timestamp - prior.timestamp) < separation for prior in selected):
            return False
        selected.append(candidate)
        return True

    semantic_budget = min(len(semantic), max(1, math.ceil(max_frames * 0.625)))
    for cue in sorted(semantic, key=lambda item: (-item.score, item.timestamp)):
        if len([item for item in selected if item.reason != "visual-change"]) >= semantic_budget:
            break
        add(cue)

    for cue in sorted(novelty, key=lambda item: (-item.score, item.timestamp)):
        if len(selected) >= max_frames:
            break
        add(cue, separation=max(0.6, duration / (max_frames * 3.0)))

    # Fill sparse/text-like videos uniformly. Include the final state because a
    # static drawing is often left on screen after speech ends.
    fill = [duration - 0.1]
    fill.extend(duration * fraction for fraction in (0.25, 0.5, 0.75, 0.05))
    for timestamp in fill:
        if len(selected) >= max_frames:
            break
        add(Cue(timestamp, 0.0, "coverage"), separation=0.35)

    return sorted(selected, key=lambda item: item.timestamp)


def extract_frames(video_path: Path, cues: list[Cue], output_dir: Path) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    rows: list[dict[str, Any]] = []
    for index, cue in enumerate(cues):
        capture.set(cv2.CAP_PROP_POS_MSEC, cue.timestamp * 1000.0)
        ok, frame = capture.read()
        if not ok:
            continue
        path = output_dir / f"request_{index:02d}_t{cue.timestamp:08.3f}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise ValueError(f"Could not write selected frame: {path}")
        rows.append(
            {
                "index": index,
                "timestamp_seconds": round(cue.timestamp, 3),
                "reason": cue.reason,
                "path": str(path),
            }
        )
    capture.release()
    return rows


def create_contact_sheet(
    items: list[dict[str, Any]],
    output_path: Path,
    columns: int = 4,
    panel_size: tuple[int, int] = (384, 240),
) -> Path:
    if not items:
        raise ValueError("Cannot create an empty contact sheet")
    rows = math.ceil(len(items) / columns)
    label_height = 28
    sheet = Image.new("RGB", (columns * panel_size[0], rows * (panel_size[1] + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, item in enumerate(items):
        image = Image.open(item["path"]).convert("RGB")
        image = ImageOps.contain(image, panel_size)
        x = (index % columns) * panel_size[0]
        y = (index // columns) * (panel_size[1] + label_height)
        panel = Image.new("RGB", panel_size, "#f2f2f2")
        panel.paste(image, ((panel_size[0] - image.width) // 2, (panel_size[1] - image.height) // 2))
        sheet.paste(panel, (x, y))
        label = item.get("label") or f"t={item.get('timestamp_seconds', 0.0):.2f}s | {item.get('reason', '')}"
        draw.text((x + 6, y + panel_size[1] + 6), str(label)[:60], fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)
    return output_path


def preprocess_request(
    video_path: Path,
    transcript_value: Any,
    events_value: Any,
    request_text: str,
    output_dir: Path,
    max_frames: int = 8,
) -> dict[str, Any]:
    transcript = clean_transcript(transcript_value, request_text)
    duration, fps, frame_count = _video_info(video_path)
    semantic = _cluster_cues(semantic_cues(transcript, events_value), duration)
    novelty = visual_novelty_cues(video_path)
    selected = select_timestamps(duration, semantic, novelty, max_frames=max_frames)
    frames = extract_frames(video_path, selected, output_dir / "frames")
    contact_sheet = create_contact_sheet(frames, output_dir / "request_contact_sheet.jpg")
    manifest = {
        "video": {
            "path": str(video_path),
            "duration_seconds": round(duration, 3),
            "fps": round(fps, 3),
            "frame_count": frame_count,
        },
        "instruction_text": transcript["text"] or str(request_text or "").strip(),
        "transcript_segments": transcript["segments"],
        "selected_frames": frames,
        "contact_sheet": str(contact_sheet),
    }
    (output_dir / "request_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--transcript-json", default="{}")
    parser.add_argument("--events-json", default="[]")
    parser.add_argument("--request-text", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-frames", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest = preprocess_request(
        Path(args.video),
        args.transcript_json,
        args.events_json,
        args.request_text,
        Path(args.output_dir),
        max_frames=args.max_frames,
    )
    print(json.dumps(manifest, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
