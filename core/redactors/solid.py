import cv2
import numpy as np

from core.redactors.base import Redactor
from core.types import Region


class SolidFillRedactor(Redactor):
    name = "Solid Fill"

    def apply(self, img: np.ndarray, region: Region, strength: int) -> np.ndarray:
        y1, y2 = region.y, region.y + region.h
        x1, x2 = region.x, region.x + region.w
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)
        return img
