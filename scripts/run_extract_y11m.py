"""Resumable dev-only feature extraction with yolo11m into data/processed/features_y11m (keeps the machine awake).

  python -m scripts.run_extract_y11m

Uses data/n3_night/exp_y11m/config.yaml (features_dir=features_y11m, weights=models/yolo11m.pt) and the dev-only split file
(train + val + dev_new = 1,276 ids; held-out ids are never listed). The run summary goes to the experiment folder, not to
data/processed/extract_summary.json (an earlier run overwrote that file once).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "data/n3_night/exp_y11m"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

if sys.platform == "win32":
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

import extract_features as ef  # noqa: E402

_save = ef.save_json
ef.save_json = lambda obj, path: _save(obj, EXP / "extract_summary_y11m.json") if "extract_summary" in str(path) else _save(obj, path)
sys.argv = ["extract_features.py", "--config", str(EXP / "config.yaml"), "--no-cnn"]
raise SystemExit(ef.main())
