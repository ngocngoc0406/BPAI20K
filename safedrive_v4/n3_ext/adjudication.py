"""Adjudication of K3 scene attributes, not collision labels or detector boxes."""
import hashlib
import json

from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS


def adjudicate(a: dict, b: dict, decisions: dict, reviewer: str, known: set[str]) -> dict:
    if not reviewer.strip() or not a or not b or (set(a) | set(b)) - known:
        raise ValueError("Missing reviewer, empty input or unknown task")
    common = set(a) & set(b)
    if set(decisions) - common:
        raise ValueError("Decision without two independent responses")
    accepted, pending = {}, []
    for tid in sorted(common):
        merged = {}
        differences = {k for k in ANSWER_FIELDS if a[tid][k] != b[tid][k]}
        supplied = decisions.get(tid, {})
        if set(supplied) - differences:
            raise ValueError("Unexpected adjudication field")
        for key, allowed in ANSWER_FIELDS.items():
            value = a[tid][key] if key not in differences else supplied.get(key)
            if value is not None and value not in allowed:
                raise ValueError("Invalid adjudication value")
            merged[key] = value
        if None in merged.values():
            pending.append(tid)
        else:
            accepted[tid] = merged
    digest = lambda data: hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    return dict(schema="k3-scene-adjudication-v1", reviewer=reviewer, source_sha256=[digest(a),digest(b)],
                decisions=decisions, accepted=accepted, pending=pending, missing_two_reviews=sorted(known-common))
