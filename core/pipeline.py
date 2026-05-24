from typing import Iterable

import numpy as np

from core.types import Region


def process(
    img: np.ndarray,
    detectors: Iterable,
    redactor,
    strength: int,
    manual_regions: Iterable[Region] = (),
):
    """Run all detectors on `img`, then apply `redactor` over every region.

    Returns (redacted_image, all_regions). Input image is not mutated.
    """
    h, w = img.shape[:2]
    regions: list[Region] = [r.clamped(w, h) for r in manual_regions]
    for det in detectors:
        for r in det.detect(img):
            regions.append(r.clamped(w, h))

    out = img.copy()
    for r in regions:
        if r.w > 0 and r.h > 0:
            out = redactor.apply(out, r, strength)
    return out, regions
