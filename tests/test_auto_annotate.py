"""Integrity rules of the AI-assisted annotation pipeline (no model / data needed)."""
import csv
import json

import pytest

import scripts.auto_annotate as AA


def test_machine_cannot_write_human_verified():
    with pytest.raises(AssertionError):
        AA.label("good", "HUMAN_VERIFIED", 1.0, "m", {})


def test_disagreement_is_uncertain_and_agreement_is_proposed():
    u = AA.merge_cat("lighting", "good", "glare", False, False, "m", {})
    assert u["status"] == "UNCERTAIN" and u["label"] is None and u["candidates"] == ["good", "glare"]
    p = AA.merge_cat("lighting", "low", "low", True, False, "m", {})
    assert p["status"] == "AI_PROPOSED" and p["label"] == "low" and p["confidence"] < 0.8
    assert AA.merge_cat("lighting", None, "low", False, False, "m", {})["status"] == "UNKNOWN"
    assert AA.merge_diff(2, 4, "m", {})["status"] == "UNCERTAIN"
    assert AA.merge_diff(2, 3, "m", {})["label"] == "3"


def test_ingest_requires_reviewer_and_valid_value(tmp_path, monkeypatch):
    out = tmp_path / "auto"
    (out / "k3_ai_proposals").mkdir(parents=True)
    (out / "night_r2_ai_proposals").mkdir()
    (out / "human_review_queue").mkdir()
    lab = AA.label(None, "UNCERTAIN", 0.3, "m", {}, candidates=["good", "glare"])
    (out / "k3_ai_proposals/k3_proposals.json").write_text(json.dumps({"clips": {"c1": {"fields": {"lighting": lab, "occlusion": dict(lab)}}}}))
    box = AA.label("Car", "UNCERTAIN", 0.4, "m", {"flags": []}, box_xywh=[1, 1, 50, 50], box_id=0)
    (out / "night_r2_ai_proposals/night_r2_proposals.json").write_text(json.dumps({"images": {"N051.jpg": {"boxes": [box]}}}))
    monkeypatch.setattr(AA, "OUT", out)
    dec = tmp_path / "d.csv"
    with dec.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "item_id", "field", "action", "value", "reviewer", "time"])
        w.writerow(["K3", "c1", "lighting", "edit", "glare", "Reviewer X", "2026-12-10T10:00"])
        w.writerow(["K3", "c1", "occlusion", "accept", "heavy", "", "2026-12-10T10:01"])        # no reviewer -> ignored
        w.writerow(["night_r2", "N051.jpg", "box0", "edit", "Spaceship", "Reviewer X", "t"])      # invalid class -> ignored
    AA.ingest(dec)
    K = json.loads((out / "k3_ai_proposals/k3_proposals.json").read_text())["clips"]["c1"]["fields"]
    assert K["lighting"]["status"] == "HUMAN_VERIFIED" and K["lighting"]["label"] == "glare" and K["lighting"]["reviewer"] == "Reviewer X"
    assert K["occlusion"]["status"] == "UNCERTAIN"
    N = json.loads((out / "night_r2_ai_proposals/night_r2_proposals.json").read_text())["images"]["N051.jpg"]["boxes"][0]
    assert N["status"] == "UNCERTAIN" and N["label"] == "Car"
    hist = (out / "human_review_queue/history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(hist) == 1 and json.loads(hist[0])["before"]["status"] == "UNCERTAIN"
