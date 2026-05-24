import cv2
import numpy as np

from core.redactors.base import Redactor
from core.types import Region


class PixelateRedactor(Redactor):
    name = "Pixelate"

    def apply(self, img: np.ndarray, region: Region, strength: int) -> np.ndarray:
        y1, y2 = region.y, region.y + region.h
        x1, x2 = region.x, region.x + region.w
        roi = img[y1:y2, x1:x2]
        if not roi.size:
            return img
        h, w = roi.shape[:2]
        # `strength` runs 11–199; map to block size 4–40-ish
        block = max(4, strength // 5)
        small_w = max(1, w // block)
        small_h = max(1, h // block)
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        img[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        return img
