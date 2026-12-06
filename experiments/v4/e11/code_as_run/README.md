# Code that actually produced the E11 results

The files in this folder are the exact files executed for E11 (2026-12-03/04). Their sha256 values equal
`../e11_lock.json` (lock v1).

After the run, the modules were moved from `safedrive_v4/frame_al/` to `safedrive_v4/n3_ext/`. Reason: the E10 code lock pins
every `frame_al/*.py`, and the new files made the E10 lock verification fail. The only edits were import paths and file paths (in
the code, in scripts/run_e11.py (lock file name) and in the preregistration text). No logic changed.

`../e11_lock_v2.json` pins the moved files. `scripts/run_e11.py analyse` verifies v2 and reproduces `analysis.json` byte-for-byte
from the same unit results.
