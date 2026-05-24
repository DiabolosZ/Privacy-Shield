# 🛡️ Privacy Shield

A Streamlit + OpenCV image redaction tool. Auto-detects faces and lets you
draw extra regions directly on the image to redact.

## ✨ What's new

- **Draw-on-image canvas** replaces the old D-pad — click/drag to place
  rectangles, move/resize with handles, undo/clear from the toolbar.
- **Pluggable detectors**: MediaPipe (recommended, catches profile faces)
  and Haar cascade (fast frontal-only fallback).
- **Multiple redaction styles**: Pixelate (irreversible), Gaussian Blur,
  Solid Fill.
- **Modular pipeline**: add a new detector or redactor by dropping a file
  into `core/detectors/` or `core/redactors/`.
- **EXIF stripping** on PNG export + optional **audit JSON** sidecar.

## 📁 Layout

```
app.py                       # thin Streamlit shell
core/
├── pipeline.py              # detectors ➜ redactor composition
├── types.py                 # Region dataclass
├── detectors/
│   ├── base.py              # Detector ABC
│   ├── haar_face.py
│   └── mediapipe_face.py
└── redactors/
    ├── base.py              # Redactor ABC
    ├── blur.py
    ├── pixelate.py
    └── solid.py
```

## 🛠️ Install & run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

> If `mediapipe` fails to install on your platform, the app still works —
> the MediaPipe detector is auto-hidden and the Haar detector becomes the
> default.

## ➕ Adding a new detector

1. Create `core/detectors/my_detector.py`:
   ```python
   from core.detectors.base import Detector
   from core.types import Region

   class MyDetector(Detector):
       name = "My Detector"
       def detect(self, img):
           return [Region(x, y, w, h, "my-label", confidence)]
   ```
2. Register it in `app.py`'s detector multiselect.

Redactors follow the same pattern in `core/redactors/`.
