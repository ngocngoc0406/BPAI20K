"""State of the OFFICIAL E10 run for the pre-run guards of the E10 tests.

Before E10 was run, the guards asserted that experiments/v4/e10_main and any authorization file were ABSENT. E10 was then run
once, under code lock v7 with the owner's authorization (2026-12-03). The guards keep their purpose (no test may run E10, create,
change or remove its official output, or create an authorization): e10_main is accepted only if the official run is completed
and verifiable (run manifest bound to lock v7 and to the owner's authorization file by sha256), and only if its content is
unchanged since the start of the test session.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E10_MAIN = ROOT / "experiments" / "v4" / "e10_main"
AUTH = ROOT / "experiments" / "v4" / "e10_authorization.json"
LOCK_V7 = ROOT / "experiments" / "v4" / "e10_preregistration" / "e10_protocol_lock_v7.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def official_run_completed() -> bool:
    m = E10_MAIN / "orchestrator_run_manifest.json"
    if not (m.is_file() and AUTH.is_file() and LOCK_V7.is_file()):
        return False
    j = json.loads(m.read_text(encoding="utf-8"))
    lock = json.loads(LOCK_V7.read_text(encoding="utf-8"))
    return (j.get("id") == "E10" and j.get("n_units") == 40 and bool(j.get("completed"))
            and j.get("lock_sha256") == lock.get("lock_sha256") and j.get("authorization_sha256") == _sha(AUTH))


def _snapshot() -> tuple:
    if not E10_MAIN.exists():
        return ()
    return tuple(sorted((str(p.relative_to(E10_MAIN)), p.stat().st_size, p.stat().st_mtime_ns) for p in E10_MAIN.rglob("*") if p.is_file()))


SESSION_SNAPSHOT = _snapshot()


def official_out_untouched() -> bool:
    """True if e10_main is absent, or is the completed official run and unchanged since the test session started."""
    if not E10_MAIN.exists():
        return SESSION_SNAPSHOT == ()
    return official_run_completed() and _snapshot() == SESSION_SNAPSHOT


def is_owner_authorization(p: Path) -> bool:
    return Path(p).resolve() == AUTH.resolve() and official_run_completed()
