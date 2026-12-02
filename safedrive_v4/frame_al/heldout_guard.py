"""Held-out protection for frame-level active learning (design §2.4, approved decision Q3).

Two independent checks, both FAIL-CLOSED:
  1. id      the video id is a held-out id of data/processed/splits_full.json (test + test_ext);
  2. content the SHA-256 of the file's raw bytes is in the held-out content registry.

The registry is built once by `build_registry` from the RAW BYTES of the held-out video files only (approved: hashing only; no labels
are read, nothing is decoded, no frames / features are extracted). It stores {video_id, sha256, size_bytes} and deliberately NO
path: the raw folder layout encodes the clip label (…/positive/…, …/negative/…), which must not leak into the registry.
Limitation (reported): the content check catches byte-identical copies only (a re-encoded or trimmed clip has a different hash).

    python -m safedrive_v4.frame_al.heldout_guard --build        # writes data/processed/n3_07a/heldout_video_sha256.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

REGISTRY = "data/processed/n3_07a/heldout_video_sha256.json"
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")
CHUNK = 1 << 20


class HeldOutVideo(PermissionError):
    """A held-out video (by id or by content) was offered to the active-learning pipeline."""


class RegistryMissing(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(p: str | Path) -> Path:
    from src.utils.config import resolve
    return resolve(str(p))


def heldout_ids(splits_path: str | Path = "data/processed/splits_full.json") -> frozenset[str]:
    sp = json.loads(_resolve(splits_path).read_text(encoding="utf-8"))
    return frozenset(sp["test"]) | frozenset(sp.get("test_ext", []))


def build_registry(out: str | Path = REGISTRY, raw_dir: str | Path | None = None, ids: frozenset[str] | None = None,
                   overwrite: bool = False) -> dict:
    """Hash the raw bytes of every held-out video file. Records no path."""
    out = _resolve(out)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists (pass overwrite=True to rebuild)")
    if raw_dir is None:
        from src.utils.config import load_config
        raw_dir = load_config()["paths"]["raw_dir"]
    raw_dir = _resolve(raw_dir)
    ids = ids if ids is not None else heldout_ids()
    by_stem: dict[str, list[Path]] = {}
    for p in raw_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXT and p.stem in ids:
            by_stem.setdefault(p.stem, []).append(p)
    entries, missing = [], sorted(v for v in ids if v not in by_stem)
    for v in sorted(by_stem):
        for p in sorted(by_stem[v]):
            entries.append({"video_id": v, "sha256": sha256_file(p), "size_bytes": p.stat().st_size})
    reg = {"what": "SHA-256 of the raw bytes of held-out videos (test + test_ext); no paths, no labels",
           "created": datetime.now().isoformat(timespec="seconds"), "n_ids": len(ids), "n_files": len(entries),
           "missing_ids": missing, "entries": entries}
    reg["registry_sha256"] = hashlib.sha256(json.dumps(reg["entries"], sort_keys=True).encode()).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reg, indent=1), encoding="utf-8")
    return reg


class HeldOutGuard:
    def __init__(self, ids: frozenset[str] | None = None, registry: str | Path | None = REGISTRY, require_registry: bool = True):
        self.ids = ids if ids is not None else heldout_ids()
        self.shas: frozenset[str] = frozenset()
        self.registry_sha256 = None
        path = _resolve(registry) if registry is not None else None
        if path is not None and path.exists():
            reg = json.loads(path.read_text(encoding="utf-8"))
            if hashlib.sha256(json.dumps(reg["entries"], sort_keys=True).encode()).hexdigest() != reg["registry_sha256"]:
                raise RuntimeError("held-out registry is corrupted (registry_sha256 mismatch)")
            self.shas = frozenset(e["sha256"] for e in reg["entries"])
            self.registry_sha256 = reg["registry_sha256"]
        self.require_registry = require_registry

    def check_video_id(self, video_id: str) -> None:
        if video_id in self.ids:
            raise HeldOutVideo(f"video id {video_id} is held-out")

    def check_file(self, path: str | Path) -> str:
        """Refuses a held-out file BEFORE anything decodes it; returns the file's SHA-256 (used as the user video id)."""
        path = Path(path)
        if not self.shas and self.require_registry:
            raise RegistryMissing("held-out content registry missing: refusing user videos (fail-closed); "
                                  "build it with `python -m safedrive_v4.frame_al.heldout_guard --build`")
        self.check_video_id(path.stem)
        sha = sha256_file(path)
        if sha in self.shas:
            raise HeldOutVideo("file content matches a held-out video")
        return sha


def main(argv=None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    if "--build" not in argv:
        print(__doc__)
        return
    reg = build_registry(overwrite="--overwrite" in argv)
    print(json.dumps({k: reg[k] for k in ("n_ids", "n_files", "missing_ids", "registry_sha256")}, indent=1))


if __name__ == "__main__":
    main()
