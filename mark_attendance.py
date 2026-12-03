import cv2
import face_recognition
import pickle
import numpy as np
from datetime import datetime
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PKL_PATH = os.path.join(BASE_DIR, "encoded_faces.pkl")
CSV_PATH = os.path.join(BASE_DIR, "Attendance.csv")

# Load encoded faces
if not os.path.exists(PKL_PATH):
    print(f"Error: {PKL_PATH} not found! Please run 'python train_faces.py' first.")
    exit(1)

with open(PKL_PATH, "rb") as f:
    known_faces = pickle.load(f)

# Handle both dictionary and tuple formats
if isinstance(known_faces, dict):
    known_encodings = known_faces.get("encodings", [])
    known_names = known_faces.get("names", [])
elif isinstance(known_faces, tuple):
    known_encodings, known_names = known_faces
else:
    raise TypeError("encoded_faces.pkl format not recognized!")

if len(known_encodings) == 0:
    print("Error: No face encodings found in encoded_faces.pkl. Please run 'python train_faces.py' first.")
    exit(1)

print(f"Loaded {len(known_encodings)} encodings for {len(set(known_names))} person(s): {', '.join(sorted(set(known_names)))}")

# Initialize attendance file
if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_csv(CSV_PATH, index=False)

# Track marked students
marked_today = set()
try:
    df_curr = pd.read_csv(CSV_PATH)
    today_str = datetime.now().strftime("%d/%m/%Y")
    if "Date" in df_curr.columns and "Name" in df_curr.columns:
        for _, row in df_curr.iterrows():
            if str(row["Date"]).strip() == today_str:
                marked_today.add(str(row["Name"]).strip().upper())
except Exception:
    pass

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access camera.")
    exit(1)

print("\nSmart Attendance System active. Press 'q' to Quit.")

process_this_frame = True
face_locations = []
face_names = []
face_confidences = []
MATCH_THRESHOLD = 0.50

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to access camera frame.")
        break

    if process_this_frame:
        # Downscale frame to 1/4 for fast detection
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        face_confidences = []

        for face_encoding in face_encodings:
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_idx = np.argmin(face_distances)
            min_dist = face_distances[best_match_idx]

            if min_dist < MATCH_THRESHOLD:
                name = known_names[best_match_idx].upper()
                confidence = int((1.0 - min_dist) * 100)

                # Mark attendance once per day
                if name not in marked_today:
                    marked_today.add(name)
                    now = datetime.now()
                    dt_str = now.strftime("%d/%m/%Y")
                    tm_str = now.strftime("%H:%M:%S")

                    new_entry = pd.DataFrame([[name, dt_str, tm_str]], columns=["Name", "Date", "Time"])
                    new_entry.to_csv(CSV_PATH, mode="a", header=not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0, index=False)
                    print(f"Attendance marked for: {name} at {tm_str}")
            else:
                name = "UNKNOWN"
                confidence = 0

            face_names.append(name)
            face_confidences.append(confidence)

    process_this_frame = not process_this_frame

    # Draw rectangles and labels
    for (top, right, bottom, left), name, conf in zip(face_locations, face_names, face_confidences):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        if name != "UNKNOWN":
            box_color = (0, 220, 0)
            label = f"{name} ({conf}%)"
        else:
            box_color = (0, 0, 230)
            label = "UNKNOWN"

        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
        cv2.rectangle(frame, (left, bottom - th - 10), (left + tw + 10, bottom), box_color, cv2.FILLED)
        cv2.putText(frame, label, (left + 5, bottom - 5), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

    cv2.imshow("Smart Attendance System - Press 'q' to Quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Session terminated.")
