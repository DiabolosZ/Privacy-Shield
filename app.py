import streamlit as st
import cv2
import numpy as np
from PIL import Image

# 1. Professional Widescreen Setup
st.set_page_config(
    page_title="Privacy Shield | Automated Image Redaction Platform", 
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Minimal & Safe CSS
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .main-title { 
        font-size: 40px !important; 
        font-weight: 800 !important; 
        color: #1E3A8A !important; 
    }
    
    .stButton>button { 
        width: 100%; 
        font-weight: bold; 
    }
    </style>
""", unsafe_allow_html=True)

# 3. Main Dashboard Header
st.markdown("<h1 class='main-title'>🛡️ Privacy Shield Pixellator</h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size: 16px; color: #4B5563; margin-top: -15px;'>Enterprise-grade computer vision platform for automated face blur and interactive, pinpoint-selected data anonymization.</p>", unsafe_allow_html=True)
st.markdown("---")

# 4. State Memory Initialization
if "pos_x" not in st.session_state:
    st.session_state.pos_x = 50
if "pos_y" not in st.session_state:
    st.session_state.pos_y = 50
if "saved_targets" not in st.session_state:
    st.session_state.saved_targets = []

# ==============================================================================
# 🕹️ SIDEBAR CONTROLS
# ==============================================================================
st.sidebar.markdown("### 🕹️ Redaction Control Desk")
st.sidebar.markdown("---")

st.sidebar.markdown("#### 🎛️ Redaction Strength")
blur_intensity = st.sidebar.slider("Global Blur Thickness", min_value=11, max_value=199, value=99, step=2)
st.sidebar.markdown("---")

# ==============================================================================
# 📂 MAIN PAGE UPLOADER
# ==============================================================================
uploaded_file = st.file_uploader("Drop an image anywhere below to launch the privacy workstation terminal", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
    original_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if original_img is not None:
        processed_img = original_img.copy()
        img_h, img_w, _ = processed_img.shape
        
        # Automated Face Tracker
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            face_region = processed_img[y:y+h, x:x+w]
            processed_img[y:y+h, x:x+w] = cv2.GaussianBlur(face_region, (blur_intensity, blur_intensity), 30)

        # ----------------------------------------------------------------------
        # 🎯 MANUAL TARGET OVERLAY & D-PADS
        # ----------------------------------------------------------------------
        st.sidebar.markdown("#### 🎯 Target Positioning")
        
        # Split sizing controls into custom Width and Height
        box_width = st.sidebar.slider("↔️ Mask Width", min_value=20, max_value=max(20, img_w), value=min(150, img_w), step=10)
        box_height = st.sidebar.slider("↕️ Mask Height", min_value=20, max_value=max(20, img_h), value=min(50, img_h), step=10)
        
        max_x = max(1, img_w - box_width)
        max_y = max(1, img_h - box_height)
        st.session_state.pos_x = max(0, min(st.session_state.pos_x, max_x))
        st.session_state.pos_y = max(0, min(st.session_state.pos_y, max_y))

        # Movement Callbacks
        def fast_up(): st.session_state.pos_y = max(0, st.session_state.pos_y - 150)
        def fast_down(): st.session_state.pos_y = min(max_y, st.session_state.pos_y + 150)
        def fast_left(): st.session_state.pos_x = max(0, st.session_state.pos_x - 150)
        def fast_right(): st.session_state.pos_x = min(max_x, st.session_state.pos_x + 150)

        def slow_up(): st.session_state.pos_y = max(0, st.session_state.pos_y - 15)
        def slow_down(): st.session_state.pos_y = min(max_y, st.session_state.pos_y + 15)
        def slow_left(): st.session_state.pos_x = max(0, st.session_state.pos_x - 15)
        def slow_right(): st.session_state.pos_x = min(max_x, st.session_state.pos_x + 15)

        # Target Management Callbacks (Now saves both width and height!)
        def lock_target():
            st.session_state.saved_targets.append({
                "x": st.session_state.pos_x,
                "y": st.session_state.pos_y,
                "w": box_width,
                "h": box_height
            })
            
        def clear_targets():
            st.session_state.saved_targets = []

        # Target Management UI
        st.sidebar.markdown("---")
        st.sidebar.write("💾 **Target Management:**")
        col_lock, col_clear = st.sidebar.columns(2)
        with col_lock:
            st.button("➕ Lock Target", on_click=lock_target, help="Saves the current blur in place.")
        with col_clear:
            st.button("🧹 Clear All", on_click=clear_targets, help="Removes all locked targets.")
        st.sidebar.markdown("---")

        # Fast D-Pad
        st.sidebar.write("⚡ **Fast D-Pad (Macro-Jumps):**")
        f1_col1, f1_col2, f1_col3 = st.sidebar.columns(3)
        with f1_col2: st.button("⏫ UP", on_click=fast_up, key="f_up")
        f2_col1, f2_col2, f2_col3 = st.sidebar.columns(3)
        with f2_col1: st.button("⏪ L", on_click=fast_left, key="f_left")
        with f2_col2: st.markdown("<div style='text-align: center; margin-top: 10px; font-weight: bold; color: #EF4444;'>FAST</div>", unsafe_allow_html=True)
        with f2_col3: st.button("R ⏩", on_click=fast_right, key="f_right")
        f3_col1, f3_col2, f3_col3 = st.sidebar.columns(3)
        with f3_col2: st.button("⏬ DN", on_click=fast_down, key="f_down")

        # Precision D-Pad
        st.sidebar.write("🕹️ **Precision D-Pad (Micro-Nudges):**")
        p1_col1, p1_col2, p1_col3 = st.sidebar.columns(3)
        with p1_col2: st.button("🔼 UP", on_click=slow_up, key="s_up")
        p2_col1, p2_col2, p2_col3 = st.sidebar.columns(3)
        with p2_col1: st.button("◀️ L", on_click=slow_left, key="s_left")
        with p2_col2: st.markdown("<div style='text-align: center; margin-top: 10px; font-weight: bold; color: #10B981;'>SLOW</div>", unsafe_allow_html=True)
        with p2_col3: st.button("R ▶️", on_click=slow_right, key="s_right")
        p3_col1, p3_col2, p3_col3 = st.sidebar.columns(3)
        with p3_col2: st.button("🔽 DN", on_click=slow_down, key="s_down")

        # ----------------------------------------------------------------------
        # 🔒 APPLY ALL BLURS & OVERLAYS
        # ----------------------------------------------------------------------
        preview_img = processed_img.copy()

        # 1. Process all "Locked" targets from memory using their saved individual sizes
        for target in st.session_state.saved_targets:
            tx, ty, tw, th = target["x"], target["y"], target["w"], target["h"]
            y1, y2 = max(0, ty), min(img_h, ty + th)
            x1, x2 = max(0, tx), min(img_w, tx + tw)
            
            # Apply blur for locked targets
            target_slice = processed_img[y1:y2, x1:x2]
            if target_slice.size > 0:
                processed_img[y1:y2, x1:x2] = cv2.GaussianBlur(target_slice, (blur_intensity, blur_intensity), 30)
                
            # Draw a Blue box on the preview to indicate a Locked Target
            cv2.rectangle(preview_img, (x1, y1), (x2, y2), (255, 165, 0), 3)

        # 2. Process the Active "Cursor" Target using the current slider sizes
        ay1, ay2 = st.session_state.pos_y, st.session_state.pos_y + box_height
        ax1, ax2 = st.session_state.pos_x, st.session_state.pos_x + box_width
        
        # Apply blur for active cursor
        active_slice = processed_img[ay1:ay2, ax1:ax2]
        if active_slice.size > 0:
            processed_img[ay1:ay2, ax1:ax2] = cv2.GaussianBlur(active_slice, (blur_intensity, blur_intensity), 30)
            
        # Draw a Thick Red box to indicate the Active Cursor
        cv2.rectangle(preview_img, (ax1, ay1), (ax2, ay2), (0, 0, 255), 4)

        # ----------------------------------------------------------------------
        # 🖥️ RENDER WORKSPACE TERMINAL
        # ----------------------------------------------------------------------
        st.markdown("### 🖥️ High-Resolution Privacy Mapping Terminal")
        st.info(f"📋 **System Data Logs:** Automated AI masks: `{len(faces)}`. Manually Locked Targets: `{len(st.session_state.saved_targets)}`.")
        
        preview_rgb = cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB)
        final_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        col_workspace, col_output = st.columns(2)
        with col_workspace:
            st.markdown("#### 🔍 Active Targeting Workspace")
            st.image(Image.fromarray(preview_rgb), use_container_width=True, caption="Red = Active Cursor | Orange = Locked Targets")
        with col_output:
            st.markdown("#### 🔒 Final Protected Result")
            st.image(Image.fromarray(final_rgb), use_container_width=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            _, final_encoded = cv2.imencode('.png', processed_img)
            st.download_button(
                label="📥 Download Sanitized Asset",
                data=final_encoded.tobytes(),
                file_name="privacy_shield_protected.png",
                mime="image/png"
            )
    else:
        st.error("Failed to decode the image. Please try uploading a different file.")