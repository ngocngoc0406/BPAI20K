"""N3-07A step 5: build the blind K3 annotation batch (200 dev keyframes, 50 % perception-hard H = small_far | empty).

Writes data/n3_k3/annotator_sheet.csv (give a copy to each annotator) and data/n3_k3/coordinator/ (key + salt; coordinator only).
After annotation: python -c "from safedrive_v4.n3_ext.k3_validation import analyse; print(analyse(A, B, KEY))".
"""
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safedrive_v4.n3_ext import e11  # noqa: E402
from safedrive_v4.n3_ext.hard_groups import HardGroups, raw_proxies  # noqa: E402
from safedrive_v4.n3_ext.k3_validation import build_batch  # noqa: E402
from safedrive_v4.n3_07a.data import FrameStudy  # noqa: E402

out = ROOT / "data/n3_k3"
if (out / "annotator_sheet.csv").exists():
    sys.exit("batch exists; not overwritten")
study = FrameStudy()
fr = study.frames(study.dev, min_step=10)
raw = raw_proxies(study, fr.video_id, fr.step)
G = HardGroups.fit(raw).assign(raw)
H = G[list(e11.HARD)].any(axis=1).values
salt = secrets.token_hex(16)
info = build_batch(fr, G, H, 200, 20261203, salt, out)
(out / "coordinator").mkdir(exist_ok=True)
(out / "coordinator_key.json").replace(out / "coordinator/coordinator_key.json")
(out / "coordinator/salt.txt").write_text(salt, encoding="utf-8")
print(info)
