"""Protocol / code integrity for E9.

lock_sha()        recomputes the sha256 of experiments/v4/n3_07a_protocol_lock.json (without its own 'lock_sha256' field) and
                  raises ProtocolMismatch if it differs from the stored value (the lock file was edited).
code_hashes()     sha256 of every safedrive_v4/n3_07a/*.py file (recorded in every artefact; the runner refuses to resume a run
                  whose recorded code hashes differ from the current ones).
amendments_sha()  sha256 of the amendments file (part of the run manifest).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

LOCK = "experiments/v4/n3_07a_protocol_lock.json"
AMENDMENTS = "experiments/v4/n3_07a_protocol_amendments.json"


class ProtocolMismatch(RuntimeError):
    pass


def _resolve(p: str) -> Path:
    from safedrive_v4.config import resolve
    return resolve(p)


def lock_sha(path: str = LOCK) -> str:
    d = json.loads(_resolve(path).read_text(encoding="utf-8"))
    stored = d.pop("lock_sha256", None)
    calc = hashlib.sha256(json.dumps(d, indent=1).encode()).hexdigest()
    if stored != calc:
        raise ProtocolMismatch(f"protocol lock was modified: stored {str(stored)[:12]} != recomputed {calc[:12]}")
    return calc


def code_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {f"safedrive_v4/n3_07a/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))}


def amendments_sha(path: str = AMENDMENTS) -> str:
    return hashlib.sha256(_resolve(path).read_bytes()).hexdigest()


def file_sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
