"""External artifacts for E10: what a clean clone needs that is deliberately NOT in Git. Verification / copy tool only: it never
trains, scores, decodes or runs anything.

  part "files"   experiments/v4/e10_preregistration/external_artifacts.json: dataset-derived feature caches, labels, models,
                 PRE-E10 result files (path + sha256);
  part "videos"  experiments/v4/e10_preregistration/dev_video_inventory.json (pinned by the code lock): the registered dev raw
                 videos FrameStudy requires (relative path, name, size, sha256 of the raw bytes). Held-out videos are never listed
                 and never copied; in a provisioned copy their presence is refused.

    python scripts/e10_artifacts.py export                                  # write the file list (refuses to overwrite)
    python scripts/e10_artifacts.py verify [--allow-other-videos]           # exit 2 = BLOCKED (reasons printed)
    python scripts/e10_artifacts.py provide --source DIR [--part files|videos|all] [--link]

`verify` checks both parts (video content included) and refuses, in a provisioned copy, any video file that is not in the
inventory (held-out included). `--allow-other-videos` is for the original data directory, which also holds held-out and other
videos: they are then only COUNTED (never named, never read). Run `verify` BEFORE the E10 preflight.
`provide` is all-or-nothing per part: every source file is verified (size and sha256) before the first copy, nothing is replaced,
nothing else is searched for or substituted. `--link` creates hard links for videos (same volume only) instead of copies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safedrive_v4.frame_al import e10_prereg as P  # noqa: E402

LIST = f"{P.OUT}/external_artifacts.json"
PRE_E10_DIR = "experiments/v4/pre_e10_diagnostic"
FEATURES = "data/processed/features/"
SPLIT = "data/processed/splits_full.json"


def _sha(p: Path) -> str:
    return P._hash_file(Path(p))


def _lock_artifacts() -> dict:
    return json.loads((ROOT / P.OUT / P.LOCK_CODE).read_text(encoding="utf-8"))["code_lock"]["artifacts"]


def _in_git() -> set:
    r = subprocess.run(["git", "ls-files", "-z"], capture_output=True, cwd=str(ROOT), check=True)
    return {x for x in r.stdout.decode().split("\0") if x}


def _heldout_ids(split_file: Path) -> set:
    sp = json.loads(split_file.read_text(encoding="utf-8"))
    return set(sp["test"]) | set(sp.get("test_ext", []))


def _raw_rel() -> str:
    return P._raw_dir().relative_to(ROOT).as_posix()


def _kind(path: str) -> str:
    if path.startswith(FEATURES):
        return "dev feature cache (derived from the dataset; do not redistribute)"
    if path.startswith("models/"):
        return "model file"
    if path == "data/annotations/nexar_train.csv":
        return "labels: the whole CSV, it ALSO contains held-out rows (the parser drops them); do not redistribute"
    if path.startswith(PRE_E10_DIR):
        return "PRE-E10 result file (experiment output, needed only to re-check its summary)"
    return "local data file"


# ------------------------------------------------------------------ part "files"
def build_list() -> dict:
    tracked = _in_git()
    lock = _lock_artifacts()
    files = {p: {"sha256": h, "pinned_by": "code lock"} for p, h in lock.items() if p not in tracked}
    for f in sorted((ROOT / PRE_E10_DIR).rglob("*")):
        if f.is_file():
            rel = f.relative_to(ROOT).as_posix()
            files[rel] = {"sha256": _sha(f), "pinned_by": "protocol lock v3" if f.name == "summary.json" else "this list"}
    for p, v in files.items():
        v["bytes"] = (ROOT / p).stat().st_size
        v["kind"] = _kind(p)
    return {"id": "E10-external-artifacts", "n": len(files), "bytes": sum(v["bytes"] for v in files.values()),
            "dev_videos": f"not in this list: see {P.DEV_VIDEO_INVENTORY} (pinned by the code lock)",
            "files": dict(sorted(files.items()))}


def check_list(listing: dict) -> list:
    """The list itself must agree with the locks. Returns problems (empty = consistent)."""
    tracked = _in_git()
    lock = _lock_artifacts()
    files = listing.get("files") or {}
    bad = [f"lock artifact neither in Git nor listed: {p}" for p in lock if p not in tracked and p not in files]
    bad += [f"listed hash differs from the code lock: {p}" for p, v in files.items() if p in lock and v["sha256"] != lock[p]]
    bad += [f"listed as code-lock artifact but not in the lock: {p}" for p, v in files.items()
            if v["pinned_by"] == "code lock" and p not in lock]
    bad += [f"listed file is neither a lock artifact nor a PRE-E10 file: {p}" for p in files
            if p not in lock and not p.startswith(PRE_E10_DIR + "/")]
    bad += [f"unsafe path: {p}" for p in files if Path(p).is_absolute() or ".." in Path(p).parts]
    summary = f"{PRE_E10_DIR}/summary.json"
    want = json.loads((ROOT / P.OUT / P.LOCK_V3).read_text(encoding="utf-8"))["provenance"]["pre_e10_summary_sha256"]
    if (files.get(summary) or {}).get("sha256") != want:
        bad.append("PRE-E10 summary hash differs from protocol lock v3")
    if listing.get("n") != len(files):
        bad.append("file count differs")
    return bad


def verify_files(listing: dict | None = None) -> dict:
    if listing is None:
        if not (ROOT / LIST).is_file():
            return {"status": "BLOCKED", "reasons": [f"{LIST} is missing"]}
        listing = json.loads((ROOT / LIST).read_text(encoding="utf-8"))
    problems = check_list(listing)
    missing, wrong = [], []
    for p, v in listing["files"].items():
        f = ROOT / p
        if not f.is_file():
            missing.append(p)
        elif _sha(f) != v["sha256"]:
            wrong.append(p)
    reasons = problems[:10] + ([f"{len(missing)} files missing, e.g. {missing[:3]}"] if missing else []) \
        + ([f"{len(wrong)} files with a different sha256, e.g. {wrong[:3]}"] if wrong else [])
    return {"status": "PASS" if not reasons else "BLOCKED", "n_listed": len(listing["files"]),
            "n_verified": len(listing["files"]) - len(missing) - len(wrong), "n_missing": len(missing), "n_wrong": len(wrong),
            "reasons": reasons}


# ------------------------------------------------------------------ part "videos"
def verify_videos(allow_other_videos: bool = False) -> dict:
    """Inventory vs registration and files: names, paths, sizes AND content sha256. Requires the split file and the dev caches
    (they define the registered dev ids); without them it is BLOCKED."""
    if not (ROOT / SPLIT).is_file():
        return {"status": "BLOCKED", "reasons": [f"{SPLIT} is missing: the registered dev videos cannot be determined"]}
    r = P.dev_video_inventory_status(content=True, exact=not allow_other_videos)
    return {"status": r["status"], "inventory_integrity": r["inventory_integrity"], "content_integrity": r["content_integrity"],
            "n_listed": r["n_listed"], "n_content_hashed": r["n_content_hashed"], "n_missing": r.get("n_missing"),
            "heldout_video_files_present": r["heldout_video_files_present"],
            "other_video_files_present": r["other_video_files_present"], "manifest_sha256": r["manifest_sha256"],
            "mode": "original data directory (other videos counted)" if allow_other_videos else "provisioned copy (exact)",
            "reasons": r["problems"]}


def verify(allow_other_videos: bool = False) -> dict:
    files, videos = verify_files(), verify_videos(allow_other_videos)
    ok = files["status"] == videos["status"] == "PASS"
    return {"status": "PASS" if ok else "BLOCKED", "files": files, "dev_videos": videos}


# ------------------------------------------------------------------ provide
def _provide_files(source: Path) -> dict:
    listing = json.loads((ROOT / LIST).read_text(encoding="utf-8"))
    problems = check_list(listing)
    if problems:
        return {"status": "BLOCKED", "reasons": problems[:10], "copied": 0}
    if not (source / SPLIT).is_file() or _sha(source / SPLIT) != listing["files"][SPLIT]["sha256"]:
        return {"status": "BLOCKED", "reasons": ["the split file in the source is missing or differs"], "copied": 0}
    held = _heldout_ids(source / SPLIT)
    leaked = [p for p in listing["files"] if p.startswith(FEATURES) and Path(p).stem.split(".")[0] in held]
    if leaked:
        return {"status": "BLOCKED", "reasons": [f"a held-out feature cache is listed: {leaked[:3]}"], "copied": 0}
    bad = [p for p, v in listing["files"].items() if not (source / p).is_file() or _sha(source / p) != v["sha256"]]
    bad += [p for p, v in listing["files"].items() if (ROOT / p).exists() and _sha(ROOT / p) != v["sha256"]]
    if bad:
        return {"status": "BLOCKED", "reasons": [f"{len(bad)} source files missing / wrong, or a different file already "
                                                 f"exists, e.g. {bad[:3]}"], "copied": 0}
    copied = 0
    for p in listing["files"]:
        if not (ROOT / p).exists():
            (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / p, ROOT / p)
            copied += 1
    return {**verify_files(listing), "copied": copied}


def _provide_videos(source: Path, link: bool) -> dict:
    inv = P._load_inventory()
    if inv is None:
        return {"status": "BLOCKED", "reasons": ["the dev video inventory is missing"], "copied": 0}
    body = {k: v for k, v in inv.items() if k != "manifest_sha256"}
    lock_sha = _lock_artifacts().get(P.DEV_VIDEO_INVENTORY)
    if P._sha(body) != inv.get("manifest_sha256") or lock_sha != _sha(ROOT / P.DEV_VIDEO_INVENTORY):
        return {"status": "BLOCKED", "reasons": ["the inventory does not verify against itself / the code lock"], "copied": 0}
    if not (ROOT / SPLIT).is_file() or not (source / SPLIT).is_file() or _sha(source / SPLIT) != _sha(ROOT / SPLIT):
        return {"status": "BLOCKED", "reasons": ["provide the files part first (the split file must match in source and "
                                                 "destination)"], "copied": 0}
    held = _heldout_ids(source / SPLIT)
    if {x["video_id"] for x in inv["videos"]} & held:
        return {"status": "BLOCKED", "reasons": ["the inventory lists a held-out video"], "copied": 0}
    rel = _raw_rel()
    src, dst = source / rel, ROOT / rel
    bad = []
    for x in inv["videos"]:
        s = src / x["path"]
        if not s.is_file() or s.stat().st_size != x["bytes"] or _sha(s) != x["sha256"]:
            bad.append(x["video_id"])
        elif (dst / x["path"]).exists() and _sha(dst / x["path"]) != x["sha256"]:
            bad.append(x["video_id"])
    if bad:
        return {"status": "BLOCKED", "reasons": [f"{len(bad)} source videos missing / wrong size or sha256, or a different file "
                                                 f"already exists at the destination, e.g. {bad[:3]}"], "copied": 0}
    copied = 0
    for x in inv["videos"]:
        d = dst / x["path"]
        if not d.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            os.link(src / x["path"], d) if link else shutil.copyfile(src / x["path"], d)
            copied += 1
    return {**verify_videos(), "copied": copied, "linked": link}


def provide(source: Path, part: str = "all", link: bool = False) -> dict:
    source = source.resolve()
    if source == ROOT:
        return {"status": "BLOCKED", "reasons": ["source and destination are the same checkout"]}
    out = {}
    if part in ("files", "all"):
        out["files"] = _provide_files(source)
        if out["files"]["status"] != "PASS":
            return {"status": "BLOCKED", **out}
    if part in ("videos", "all"):
        out["dev_videos"] = _provide_videos(source, link)
    return {"status": "PASS" if all(v["status"] == "PASS" for v in out.values()) else "BLOCKED", **out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("command", choices=("export", "verify", "provide"))
    ap.add_argument("--source")
    ap.add_argument("--part", choices=("files", "videos", "all"), default="all")
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--allow-other-videos", action="store_true")
    a = ap.parse_args(argv)
    if a.command == "export":
        if (ROOT / LIST).exists():
            print(f"{LIST} exists: not overwritten")
            return 2
        listing = build_list()
        problems = check_list(listing)
        if problems:
            print(json.dumps({"status": "BLOCKED", "reasons": problems[:10]}, indent=1))
            return 2
        (ROOT / LIST).write_bytes(json.dumps(listing, indent=1).encode("utf-8"))
        res = {"status": "WRITTEN", "n": listing["n"], "bytes": listing["bytes"]}
    elif a.command == "verify":
        res = verify(a.allow_other_videos)
    else:
        if not a.source:
            ap.error("provide needs --source")
        res = provide(Path(a.source), a.part, a.link)
    print(json.dumps(res, indent=1))
    return 0 if res["status"] in ("PASS", "WRITTEN") else 2


if __name__ == "__main__":
    raise SystemExit(main())
