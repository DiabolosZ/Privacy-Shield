from dataclasses import dataclass


@dataclass
class Region:
    x: int
    y: int
    w: int
    h: int
    label: str = "manual"
    confidence: float = 1.0

    def clamped(self, img_w: int, img_h: int) -> "Region":
        x1 = max(0, self.x)
        y1 = max(0, self.y)
        x2 = min(img_w, self.x + self.w)
        y2 = min(img_h, self.y + self.h)
        return Region(x1, y1, max(0, x2 - x1), max(0, y2 - y1), self.label, self.confidence)
