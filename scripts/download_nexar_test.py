"""Download the two labelled Nexar test splits (test-public, test-private) into data/raw/nexar_test/ (git-ignored).
Uses HF_TOKEN from .env (never printed). Roles are fixed in docs/SAFEDRIVE_V4_PERF_PLAN.md (Giai đoạn 3)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = ROOT / ".env"
if env.exists():
    for line in env.read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip()
from huggingface_hub import snapshot_download  # noqa: E402

p = snapshot_download("nexar-ai/nexar_collision_prediction", repo_type="dataset", local_dir=str(ROOT / "data/raw/nexar_test"),
                      allow_patterns=["test-public/*", "test-private/*", "solution.csv", "time_to_accident_test_map.csv",
                                      "evaluate_submission.py", "LICENSE"], max_workers=4)
print("DONE", p, flush=True)
