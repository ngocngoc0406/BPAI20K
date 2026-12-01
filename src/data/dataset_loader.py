"""Locate videos for annotated ids and expose a typed record list."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.annotation_parser import parse_annotations

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


@dataclass
class VideoRecord:
    video_id: str
    path: Path | None
    label: int
    time_of_event: float | None
    time_of_alert: float | None
    meta: dict = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.path is not None and Path(self.path).exists()


def index_videos(raw_dir: str | Path) -> dict[str, Path]:
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return {}
    return {p.stem: p for p in raw_dir.rglob("*") if p.suffix.lower() in VIDEO_EXT}


def _nan_to_none(v: object) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def load_dataset(annotations: str | Path, raw_dir: str | Path, only_available: bool = True) -> list[VideoRecord]:
    df = parse_annotations(annotations)
    vids = index_videos(raw_dir)
    recs: list[VideoRecord] = []
    for d in df.to_dict("records"):
        path = vids.get(d["video_id"])
        if only_available and path is None:
            continue
        recs.append(VideoRecord(
            video_id=d["video_id"], path=path, label=int(d["label"]),
            time_of_event=_nan_to_none(d.get("time_of_event")),
            time_of_alert=_nan_to_none(d.get("time_of_alert")),
            meta={k: d[k] for k in ("light_conditions", "weather", "scene") if k in d},
        ))
    return recs


def records_to_frame(recs: list[VideoRecord]) -> pd.DataFrame:
    return pd.DataFrame([{
        "video_id": r.video_id, "path": str(r.path) if r.path else None, "label": r.label,
        "time_of_event": np.nan if r.time_of_event is None else r.time_of_event,
        "time_of_alert": np.nan if r.time_of_alert is None else r.time_of_alert, **r.meta,
    } for r in recs])
