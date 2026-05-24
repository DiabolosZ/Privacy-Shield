import cv2
import numpy as np

from core.redactors.base import Redactor
from core.types import Region


class GaussianBlurRedactor(Redactor):
    name = "Gaussian Blur"

    def apply(self, img: np.ndarray, region: Region, strength: int) -> np.ndarray:
        k = strength if strength % 2 == 1 else strength + 1
        y1, y2 = region.y, region.y + region.h
        x1, x2 = region.x, region.x + region.w
        roi = img[y1:y2, x1:x2]
        if roi.size:
            img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 30)
        return img
