"""MediaPipe face detector using the Tasks API.

Auto-downloads a small BlazeFace model on first use and caches it on disk.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

from core.detectors.base import Detector
from core.types import Region

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
_MODEL_DIR = Path(__file__).parent / "models"
_MODEL_PATH = _MODEL_DIR / "blaze_face_short_range.tflite"


def _ensure_model() -> Path:
    if _MODEL_PATH.exists():
        return _MODEL_PATH
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(_MODEL_URL, tmp)
    os.replace(tmp, _MODEL_PATH)
    return _MODEL_PATH


class MediaPipeFaceDetector(Detector):
    name = "MediaPipe Face"

    def __init__(self, min_confidence: float = 0.5):
        options = mp_vision.FaceDetectorOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(_ensure_model())),
            min_detection_confidence=min_confidence,
        )
        self.detector = mp_vision.FaceDetector.create_from_options(options)

    def detect(self, img: np.ndarray) -> list[Region]:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        regions: list[Region] = []
        for det in result.detections or []:
            bb = det.bounding_box
            bw, bh = int(bb.width), int(bb.height)
            pad_x = int(bw * 0.08)
            pad_y = int(bh * 0.15)
            score = det.categories[0].score if det.categories else 1.0
            regions.append(
                Region(
                    int(bb.origin_x) - pad_x,
                    int(bb.origin_y) - pad_y,
                    bw + 2 * pad_x,
                    bh + 2 * pad_y,
                    "face",
                    float(score),
                )
            )
        return regions
