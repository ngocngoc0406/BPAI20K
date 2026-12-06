import numpy as np

from safedrive_v4.n3_ext.enhance import enhance, mean_luma, needs_enhance


def test_bright_frame_passes_through_identical():
    rng = np.random.default_rng(0)
    f = rng.integers(120, 255, (64, 96, 3), dtype=np.uint8)
    assert not needs_enhance(f)
    assert enhance(f) is f


def test_dark_frame_is_brightened():
    rng = np.random.default_rng(1)
    f = rng.integers(0, 40, (64, 96, 3), dtype=np.uint8)
    assert needs_enhance(f)
    out = enhance(f)
    assert out.shape == f.shape and out.dtype == np.uint8
    assert mean_luma(out) > mean_luma(f) + 0.1
