import io
import json

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Compat shim: streamlit-drawable-canvas 0.9.x calls
# `streamlit.elements.image.image_to_url`, a private API that MOVED to
# `streamlit.elements.lib.image_utils` in Streamlit >=1.30 (and gained a
# `LayoutConfig` argument). Re-expose the real function at the old location,
# adapting the old `(image, width, ...)` signature to the new one. This makes
# the canvas serve its background via the MediaFileManager (a real `/media/...`
# URL) — the mechanism the component's frontend was built for — instead of a
# base64 data URL, which the canvas loaded unreliably (blank background).
import streamlit.elements.image as _st_image  # noqa: E402

if not hasattr(_st_image, "image_to_url"):
    from streamlit.elements.lib.image_utils import image_to_url as _real_image_to_url
    from streamlit.elements.lib.layout_utils import LayoutConfig

    def _image_to_url(image, width=None, clamp=False, channels="RGB",
                      output_format="auto", image_id=None, *args, **kwargs):
        layout_config = LayoutConfig(width=width if isinstance(width, int) else None)
        return _real_image_to_url(
            image, layout_config, clamp, channels, output_format, image_id or ""
        )

    _st_image.image_to_url = _image_to_url

from streamlit_drawable_canvas import st_canvas  # noqa: E402

from core.detectors.haar_face import HaarFaceDetector
from core.detectors.mediapipe_face import MediaPipeFaceDetector
from core.pipeline import process
from core.redactors.blur import GaussianBlurRedactor
from core.redactors.pixelate import PixelateRedactor
from core.redactors.solid import SolidFillRedactor
from core.types import Region

# --------------------------------------------------------------------------
# Page chrome
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Privacy Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
      #MainMenu, footer, header {visibility: hidden;}
      .block-container {padding-top: 2rem;}
      h1.psh {font-size: 34px; font-weight: 800; color: #1E3A8A; margin-bottom: 0;}
      p.psh-sub {color: #4B5563; margin-top: -4px;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown("<h1 class='psh'>🛡️ Privacy Shield</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='psh-sub'>Drop an image — auto-detect faces, draw extra regions, export safely.</p>",
    unsafe_allow_html=True,
)

REDACTORS = {
    "Pixelate (irreversible)": PixelateRedactor(),
    "Gaussian Blur": GaussianBlurRedactor(),
    "Solid Fill": SolidFillRedactor(),
}

# --------------------------------------------------------------------------
# Sidebar — three collapsible sections, that's it
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Controls")

    with st.expander("🎨 Redaction style", expanded=True):
        style = st.selectbox("Method", list(REDACTORS.keys()), index=0)
        strength = st.slider("Strength", 11, 199, 75, step=2)

    with st.expander("🔍 Auto-detect", expanded=True):
        options = [
            "MediaPipe Face (recommended)",
            "Haar Face (fast, frontal only)",
        ]
        chosen = st.multiselect("Detectors", options, default=[options[0]])
        confidence = st.slider("Min confidence", 0.1, 0.9, 0.5, 0.05)

    with st.expander("📦 Export"):
        include_audit = st.checkbox("Include audit JSON", value=False)
        st.caption("PNG export strips EXIF by default.")

# --------------------------------------------------------------------------
# Upload
# --------------------------------------------------------------------------
uploaded = st.file_uploader(
    "Drop an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
)
if not uploaded:
    st.info("Drop a JPG or PNG above to begin.")
    st.stop()

raw = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
original = cv2.imdecode(raw, cv2.IMREAD_COLOR)
if original is None:
    st.error("Couldn't decode that file. Try another image.")
    st.stop()
img_h, img_w = original.shape[:2]

# --------------------------------------------------------------------------
# Build detector list from the multiselect
# --------------------------------------------------------------------------
detectors = []
for c in chosen:
    if c.startswith("MediaPipe"):
        detectors.append(MediaPipeFaceDetector(min_confidence=confidence))
    elif c.startswith("Haar"):
        detectors.append(HaarFaceDetector())

# --------------------------------------------------------------------------
# Canvas — manual regions by drawing
# --------------------------------------------------------------------------
st.markdown("#### ✋ Draw to add custom regions")
st.caption(
    "Click and drag to draw a rectangle. Toolbar at the bottom of the canvas: "
    "select tool to move/resize, trash to delete, undo arrow to step back."
)

MAX_W = 900
scale = min(1.0, MAX_W / img_w)
cw, ch = int(img_w * scale), int(img_h * scale)
bg_pil = Image.fromarray(cv2.cvtColor(original, cv2.COLOR_BGR2RGB)).resize((cw, ch))

canvas = st_canvas(
    fill_color="rgba(255, 50, 50, 0.25)",
    stroke_width=2,
    stroke_color="#FF3333",
    background_image=bg_pil,
    update_streamlit=True,
    height=ch,
    width=cw,
    drawing_mode="rect",
    display_toolbar=True,
    key="canvas",
)

manual_regions: list[Region] = []
if canvas.json_data and canvas.json_data.get("objects"):
    for obj in canvas.json_data["objects"]:
        if obj.get("type") != "rect":
            continue
        sx = obj.get("scaleX", 1) or 1
        sy = obj.get("scaleY", 1) or 1
        x = int(obj["left"] / scale)
        y = int(obj["top"] / scale)
        w = int(obj["width"] * sx / scale)
        h = int(obj["height"] * sy / scale)
        manual_regions.append(Region(x, y, w, h, "manual", 1.0))

# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
redactor = REDACTORS[style]
result, regions = process(original, detectors, redactor, strength, manual_regions)

n_auto = sum(1 for r in regions if r.label == "face")
n_manual = sum(1 for r in regions if r.label == "manual")
st.success(
    f"Redacted **{len(regions)}** region(s) — {n_auto} auto-detected, {n_manual} manual."
)

# --------------------------------------------------------------------------
# Before / after
# --------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    st.markdown("**Original**")
    st.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), width="stretch")
with right:
    st.markdown("**Redacted**")
    st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), width="stretch")

# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
out_pil = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
buf = io.BytesIO()
out_pil.save(buf, format="PNG")  # PNG via PIL drops EXIF

dl_cols = st.columns([1, 1, 2])
with dl_cols[0]:
    st.download_button(
        "📥 Download PNG",
        data=buf.getvalue(),
        file_name="redacted.png",
        mime="image/png",
    )

if include_audit:
    audit = {
        "source": uploaded.name,
        "image_size": {"w": img_w, "h": img_h},
        "style": style,
        "strength": strength,
        "regions": [
            {
                "x": r.x, "y": r.y, "w": r.w, "h": r.h,
                "label": r.label, "confidence": round(r.confidence, 3),
            }
            for r in regions
        ],
    }
    with dl_cols[1]:
        st.download_button(
            "📄 Audit JSON",
            data=json.dumps(audit, indent=2),
            file_name="audit.json",
            mime="application/json",
        )
