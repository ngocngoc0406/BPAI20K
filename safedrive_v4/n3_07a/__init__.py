"""N3-07A (E9): hard-image (keyframe) selection by model uncertainty.

Modules:
  labels       frame label status rules (interval-derived positive, clip-derived weak negative, unknown, ineligible)
  data         dev-only loader (never loads held-out caches), v3 folds, candidate tables (no labels), oracle with reveal log
  features     per-keyframe v3 window features (reuses the v3 functions read-only), embedding, cache and decoded difficulty proxies
  uncertainty  the six registered uncertainty metrics
  model        small bagged LightGBM ensemble with v3 parameters (handles single-class bootstraps)
  sampler      constrained frame sampler with the six registered strategies
  pilot        resource pilot (no evaluation metric is computed)
V3 is never modified; the frozen v3 model is never used for scoring.
"""
