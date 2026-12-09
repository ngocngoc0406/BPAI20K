"""Next-generation temporal risk models for SafeDrive V4 (research; dev only).

Built on the cached per-step features of the frozen V3 pipeline (src/ is imported, never modified). Every model emits a
per-video causal score stream on the same grid as V3 (stride 2 steps) so that it is scored with the exact V3 streaming
protocol (src/evaluation/streaming.py) on the same 5 video folds.
"""
