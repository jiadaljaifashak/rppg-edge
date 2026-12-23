"""The blurred demo must not leak detail outside the measured skin patches."""

from __future__ import annotations

import numpy as np

from realtime.demo import BLUR_COLS, anonymise


def test_blur_covers_everything_but_the_patches():
    img = np.random.default_rng(0).integers(0, 256, (640, 360, 3), dtype=np.uint8)
    patch = np.array([[100, 100], [160, 100], [160, 150], [100, 150]], np.int32)
    out = anonymise(img, [patch])
    assert (out[110:140, 110:150] == img[110:140, 110:150]).all()
    out[95:156, 95:166] = 0
    detail = np.abs(np.diff(out.astype(int), axis=1))
    detail[:, 94:166] = 0
    assert detail.max() < 15  # the noise itself jumps by up to 255


def test_blur_without_a_detected_face_blurs_everything():
    img = np.random.default_rng(1).integers(0, 256, (640, 360, 3), dtype=np.uint8)
    out = anonymise(img, [])
    assert np.abs(np.diff(out.astype(int), axis=0)).max() < 15 and BLUR_COLS <= 24
