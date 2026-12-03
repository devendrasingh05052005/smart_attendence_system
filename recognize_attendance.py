import cv2
import face_recognition
import pickle
import numpy as np
from datetime import datetime
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PKL_PATH = os.path.join(BASE_DIR, "encoded_faces.pkl")
CSV_PATH = os.path.join(BASE_DIR, "Attendance.csv")

# 1. Load encodings
if not os.path.exists(PKL_PATH):
    print(f"Error: {PKL_PATH} not found. Please run 'python train_faces.py' first.")
    exit(1)

with open(PKL_PATH, "rb") as f:
    data = pickle.load(f)

if isinstance(data, dict):
    encoded_faces = data.get("encodings", [])
    classNames = data.get("names", [])
elif isinstance(data, tuple):
    encoded_faces, classNames = data
else:
    print("Invalid format in encoded_faces.pkl")
    exit(1)

if len(encoded_faces) == 0:
    print("Error: No face encodings found in encoded_faces.pkl. Please run 'python train_faces.py' first.")
    exit(1)

print(f"Loaded {len(encoded_faces)} encodings for {len(set(classNames))} registered student(s): {', '.join(sorted(set(classNames)))}")

# Initialize attendance file if missing
if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
    pd.DataFrame(columns=["Name", "Time"]).to_csv(CSV_PATH, index=False)

# Track students marked today to prevent duplicate entries
attendance_marked_today = set()
try:
    df_existing = pd.read_csv(CSV_PATH)
    if "Name" in df_existing.columns and "Time" in df_existing.columns:
        today_str = datetime.now().strftime("%Y-%m-%d")
        for _, row in df_existing.iterrows():
            time_val = str(row["Time"])
            if time_val.startswith(today_str):
                attendance_marked_today.add(str(row["Name"]).strip().upper())
except Exception:
    pass

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access camera. Please check camera connections and permissions.")
    exit(1)

print("\nStarting Face Recognition Attendance System...")
print("Instructions:")
print(" - Registered faces will be highlighted with a GREEN box.")
print(" - Unregistered/unrecognized faces will show a RED box as 'UNKNOWN'.")
print(" - Attendance is recorded automatically in Attendance.csv.")
print(" - Press 'q' to Quit.\n")

process_this_frame = True
face_locations = []
face_names = []
face_confidences = []

# Distance threshold: distances < 0.50 are matches. Lower = stricter, higher = more lenient.
MATCH_THRESHOLD = 0.50

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame from camera.")
        break

    # Process every other frame for high FPS and smooth video
    if process_this_frame:
        # Downscale frame to 1/4 size for fast face detection
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect face locations and encodings
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        face_confidences = []

        for encode_face in face_encodings:
            face_distances = face_recognition.face_distance(encoded_faces, encode_face)
            best_match_index = np.argmin(face_distances)
            min_dist = face_distances[best_match_index]

            if min_dist < MATCH_THRESHOLD:
                name = classNames[best_match_index].upper()
                confidence = int((1.0 - min_dist) * 100)

                # Record attendance if not already marked today
                if name not in attendance_marked_today:
                    attendance_marked_today.add(name)
                    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    new_row = pd.DataFrame([[name, now_str]], columns=["Name", "Time"])
                    new_row.to_csv(CSV_PATH, mode="a", header=False, index=False)
                    print(f"[{now_str}] ATTENDANCE MARKED: {name} (Confidence: {confidence}%, Distance: {min_dist:.2f})")
            else:
                name = "UNKNOWN"
                confidence = 0

            face_names.append(name)
            face_confidences.append(confidence)

    process_this_frame = not process_this_frame

    # Draw boxes and labels on original frame
    for (top, right, bottom, left), name, conf in zip(face_locations, face_names, face_confidences):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        if name != "UNKNOWN":
            box_color = (0, 220, 0)  # Green for recognized
            label = f"{name} ({conf}%)"
        else:
            box_color = (0, 0, 230)  # Red for unknown
            label = "UNKNOWN"

        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
        cv2.rectangle(frame, (left, bottom - label_h - 10), (left + label_w + 10, bottom), box_color, cv2.FILLED)
        cv2.putText(frame, label, (left + 5, bottom - 5), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

    # Top info banner
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (30, 30, 30), -1)
    status_msg = f"Faces: {len(face_locations)} | Marked Today: {len(attendance_marked_today)} | Press 'q' to Quit"
    cv2.putText(frame, status_msg, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

    cv2.imshow("Smart Attendance System - Press 'q' to Quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nAttendance session ended.")
