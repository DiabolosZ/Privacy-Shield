import cv2
import numpy as np

from core.detectors.base import Detector
from core.types import Region


class HaarFaceDetector(Detector):
    name = "Haar Face"

    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)

    def detect(self, img: np.ndarray) -> list[Region]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return [
            Region(int(x), int(y), int(w), int(h), "face", 1.0)
            for (x, y, w, h) in faces
        ]
