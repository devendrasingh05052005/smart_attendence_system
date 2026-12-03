import streamlit as st
import cv2
import pickle
import face_recognition
import numpy as np
import pandas as pd
from datetime import datetime
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PKL_PATH = os.path.join(BASE_DIR, "encoded_faces.pkl")
ATT_FILE = os.path.join(BASE_DIR, "Attendance.csv")

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Smart Attendance System",
    page_icon="📸",
    layout="wide"
)

# ---------------- HEADER ----------------
st.markdown(
    """
    <h1 style='text-align: center; color: #2E86C1;'>
    📸 Smart Attendance System (AI + ML)
    </h1>
    <hr>
    """,
    unsafe_allow_html=True
)

# ---------------- LOAD MODEL ----------------
known_encodings = []
known_names = []

if os.path.exists(PKL_PATH):
    with open(PKL_PATH, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        known_encodings = data.get("encodings", [])
        known_names = data.get("names", [])
    elif isinstance(data, tuple):
        known_encodings, known_names = data
else:
    st.warning("⚠️ 'encoded_faces.pkl' not found. Please train faces first using 'python train_faces.py'.")

# ---------------- ATTENDANCE FILE ----------------
if not os.path.exists(ATT_FILE) or os.path.getsize(ATT_FILE) == 0:
    pd.DataFrame(columns=["Name", "Time"]).to_csv(ATT_FILE, index=False)

# ---------------- CONTROLS & CAMERA ----------------
left, right = st.columns([1, 2])

with left:
    st.subheader("🎛 Controls")
    
    if "run" not in st.session_state:
        st.session_state.run = False

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("▶ Start Attendance", use_container_width=True):
            st.session_state.run = True
    with col_btn2:
        if st.button("⏹ Stop Attendance", use_container_width=True):
            st.session_state.run = False

    st.markdown(
        """
        **System Status:**
        """
    )
    st.info(f"Registered Students: **{len(set(known_names))}**\n\nTotal Encodings: **{len(known_encodings)}**")

    st.markdown(
        """
        **Instructions:**
        1. Click **▶ Start Attendance** to start camera.
        2. Look directly at the webcam.
        3. Green box indicates recognized student (attendance recorded automatically).
        4. Red box indicates unrecognized face.
        5. Click **⏹ Stop Attendance** when done.
        """
    )

with right:
    st.subheader("📷 Live Camera Feed")
    frame_window = st.image([])

status_placeholder = st.empty()

if st.session_state.run:
    if len(known_encodings) == 0:
        status_placeholder.error("Cannot run attendance: No trained faces found. Run 'python train_faces.py' first.")
        st.session_state.run = False
    else:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            status_placeholder.error("Cannot access camera. Please verify camera permissions.")
            st.session_state.run = False
        else:
            status_placeholder.success("🎥 Camera is LIVE. Face the camera to mark attendance.")
            
            # Read today's marked attendance
            today_str = datetime.now().strftime("%Y-%m-%d")
            marked_today = set()
            try:
                df_curr = pd.read_csv(ATT_FILE)
                if "Time" in df_curr.columns and "Name" in df_curr.columns:
                    for _, r in df_curr.iterrows():
                        if str(r["Time"]).startswith(today_str):
                            marked_today.add(str(r["Name"]).strip().upper())
            except Exception:
                pass

            process_toggle = True
            face_locations = []
            face_names = []
            MATCH_THRESHOLD = 0.50

            while st.session_state.run:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to read camera frame.")
                    break

                if process_toggle:
                    # 1/4 scale for real-time speed in Streamlit
                    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                    face_locations = face_recognition.face_locations(rgb_small)
                    face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

                    face_names = []
                    for encode in face_encodings:
                        distances = face_recognition.face_distance(known_encodings, encode)
                        best_match = np.argmin(distances)
                        min_dist = distances[best_match]

                        if min_dist < MATCH_THRESHOLD:
                            name = known_names[best_match].upper()
                            conf = int((1.0 - min_dist) * 100)

                            if name not in marked_today:
                                marked_today.add(name)
                                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                new_df = pd.DataFrame([[name, now_str]], columns=["Name", "Time"])
                                new_df.to_csv(ATT_FILE, mode="a", header=False, index=False)
                        else:
                            name = "UNKNOWN"
                            conf = 0

                        face_names.append((name, conf))

                process_toggle = not process_toggle

                # Draw bounding boxes and text
                for (top, right, bottom, left), (name, conf) in zip(face_locations, face_names):
                    top *= 4
                    right *= 4
                    bottom *= 4
                    left *= 4

                    if name != "UNKNOWN":
                        box_color = (0, 220, 0)
                        label = f"{name} ({conf}%)"
                    else:
                        box_color = (220, 0, 0)
                        label = "UNKNOWN"

                    cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
                    cv2.putText(frame, label, (left, top - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_window.image(frame_rgb, channels="RGB")

            cap.release()

# ---------------- ATTENDANCE TABLE ----------------
st.markdown("<hr>", unsafe_allow_html=True)
st.subheader("📄 Attendance Records")

try:
    df = pd.read_csv(ATT_FILE)
except Exception:
    df = pd.DataFrame(columns=["Name", "Time"])

if df.empty:
    st.info("No attendance recorded yet.")
else:
    st.dataframe(df, use_container_width=True)

# ---------------- DOWNLOAD BUTTON ----------------
csv_data = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇ Download Attendance CSV",
    data=csv_data,
    file_name="Attendance.csv",
    mime="text/csv"
)

# ---------------- FOOTER ----------------
st.markdown(
    """
    <hr>
    <p style='text-align: center; color: gray;'>
    Smart Attendance System using AI & ML | Face Recognition
    </p>
    """,
    unsafe_allow_html=True
)
