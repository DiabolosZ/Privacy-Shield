from abc import ABC, abstractmethod

import numpy as np

from core.types import Region


class Detector(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, img: np.ndarray) -> list[Region]:
        ...
