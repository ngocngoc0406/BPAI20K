"""SafeDrive V4 frame-level active learning (N3-07A integration, docs/SAFEDRIVE_V4_N3_07A_INTEGRATION_DESIGN.md).

Builds on the locked research code in safedrive_v4/n3_07a by IMPORT ONLY (that package's hashes are frozen in the E9 manifest) and
on the v3 perception / feature code READ-ONLY. Never touches held-out data for training, tuning or selection.
"""
