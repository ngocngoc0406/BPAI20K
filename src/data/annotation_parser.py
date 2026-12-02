"""Parse Nexar collision-prediction annotations into a canonical schema.

Canonical columns:
    video_id (str, zero-padded 5 digits), label (0/1), time_of_event (s, NaN for negatives),
    time_of_alert (s, NaN for negatives), plus optional light_conditions / weather / scene.

No annotation is ever synthesised: rows that lack required fields are reported, not filled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABEL_ALIASES = ("label", "target", "collision")
ID_ALIASES = ("id", "video_id", "file_name", "filename")
OPTIONAL = ("light_conditions", "weather", "scene")


class AnnotationError(ValueError):
    pass


def _norm_id(v: object) -> str:
    s = Path(str(v).strip()).stem  # handles "positive/00012.mp4"
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s.zfill(5) if s.isdigit() else s


def label_from_folder(path: Path) -> int | None:
    """Nexar HF layout: train/positive/metadata.csv and train/negative/metadata.csv carry no label column;
    the class is defined by the folder."""
    name = path.parent.name.lower()
    return 1 if name == "positive" else 0 if name == "negative" else None


def parse_annotations(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise AnnotationError(f"Annotation file not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise AnnotationError(f"Annotation file is empty: {path}")
    cols = {c.lower().strip(): c for c in df.columns}
    id_col = next((cols[a] for a in ID_ALIASES if a in cols), None)
    lab_col = next((cols[a] for a in LABEL_ALIASES if a in cols), None)
    folder_label = label_from_folder(path) if lab_col is None else None
    if id_col is None or (lab_col is None and folder_label is None):
        raise AnnotationError(f"Missing id/label columns in {path}; found {list(df.columns)}")
    out = pd.DataFrame({
        "video_id": df[id_col].map(_norm_id),
        "label": pd.to_numeric(df[lab_col], errors="coerce") if lab_col else folder_label,
    })
    for c in ("time_of_event", "time_of_alert"):
        out[c] = pd.to_numeric(df[cols[c]], errors="coerce") if c in cols else np.nan
    for c in OPTIONAL:
        if c in cols:
            out[c] = df[cols[c]].astype(str)
    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)
    if not set(out["label"].unique()) <= {0, 1}:
        raise AnnotationError("Labels must be binary 0/1")
    return out.drop_duplicates("video_id").reset_index(drop=True)
