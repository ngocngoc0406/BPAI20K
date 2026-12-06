"""Generate a blind image package and a separate coordinator mapping for dev frames."""
import csv
import hashlib
import io
import json
import zipfile

import cv2

from safedrive_v4.n3_07a.data import FrameStudy


def build_package(picks, salt: str):
    study = FrameStudy(max_videos=100)
    mapping, tasks = {}, []
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for row in picks.itertuples():
            study.check_dev(row.video_id)
            if row.video_id not in study.dev or study.fold[row.video_id] == 1:
                raise ValueError("Frame outside pilot training pool")
            tid = hashlib.sha256(f"{salt}:{row.frame_id}".encode()).hexdigest()[:20]
            f = study.feats(row.video_id)
            from safedrive_v4.n3_07a.data import source_frame_index
            idx = source_frame_index(row.step, f.meta["source_fps"], f.fps, f.meta.get("start_s", 0))
            cap = cv2.VideoCapture(str(study.recs[row.video_id].path))
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
            finally:
                cap.release()
            if not ok:
                raise ValueError(f"Cannot decode {row.frame_id}")
            ok, jpeg = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("JPEG encoding failed")
            mapping[tid] = row.frame_id
            tasks.append((tid, jpeg.tobytes()))
        fields = io.StringIO()
        writer = csv.writer(fields)
        writer.writerow(["task_id", "difficulty", "lighting", "small_objects", "occlusion", "motion_blur", "notes"])
        for tid, jpeg in sorted(tasks):
            archive.writestr(f"images/{tid}.jpg", jpeg)
            writer.writerow([tid, "", "", "", "", "", ""])
        archive.writestr("blind.csv", fields.getvalue())
    return stream.getvalue(), json.dumps(mapping, indent=2)
