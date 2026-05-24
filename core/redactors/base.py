from abc import ABC, abstractmethod

import numpy as np

from core.types import Region


class Redactor(ABC):
    name: str = "base"

    @abstractmethod
    def apply(self, img: np.ndarray, region: Region, strength: int) -> np.ndarray:
        ...
