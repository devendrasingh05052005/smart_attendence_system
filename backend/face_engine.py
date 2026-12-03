import os
import cv2
import pickle
import numpy as np
import face_recognition
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKL_PATH = os.path.join(BASE_DIR, "encoded_faces.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "dataset")

def calculate_ear(eye_points: List[Tuple[int, int]]) -> float:
    """Calculate Eye Aspect Ratio (EAR) from 6 facial eye landmark points."""
    if not eye_points or len(eye_points) < 6:
        return 0.30
    p1, p2, p3, p4, p5, p6 = eye_points[:6]
    dist_v1 = np.linalg.norm(np.array(p2) - np.array(p6))
    dist_v2 = np.linalg.norm(np.array(p3) - np.array(p5))
    dist_h = np.linalg.norm(np.array(p1) - np.array(p4))
    if dist_h <= 1e-5:
        return 0.0
    return float((dist_v1 + dist_v2) / (2.0 * dist_h))

class FaceEngine:
    def __init__(self):
        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.match_threshold: float = 0.50
        self.camera = None
        self.is_camera_active = False
        self.last_recognized_events: List[Dict[str, Any]] = []
        self.blink_tracker: Dict[str, Dict[str, Any]] = {}
        self.load_model()

    def load_model(self) -> bool:
        """Load trained face encodings from pickle file."""
        if not os.path.exists(PKL_PATH):
            self.known_encodings = []
            self.known_names = []
            return False

        try:
            with open(PKL_PATH, "rb") as f:
                data = pickle.load(f)

            if isinstance(data, dict):
                self.known_encodings = data.get("encodings", [])
                self.known_names = data.get("names", [])
            elif isinstance(data, tuple):
                self.known_encodings, self.known_names = data
            else:
                self.known_encodings = []
                self.known_names = []

            print(f"[FaceEngine] Loaded {len(self.known_encodings)} encodings for {len(set(self.known_names))} person(s).")
            return True
        except Exception as e:
            print(f"[FaceEngine] Error loading model: {e}")
            self.known_encodings = []
            self.known_names = []
            return False

    def train_model(self) -> Dict[str, Any]:
        """Re-scan dataset folder and retrain all face encodings."""
        if not os.path.exists(DATASET_PATH):
            os.makedirs(DATASET_PATH, exist_ok=True)
            return {"status": "error", "message": "Dataset directory is empty."}

        new_encodings = []
        new_names = []
        student_folders = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])

        if not student_folders:
            return {"status": "warning", "message": "No student folders found in dataset."}

        total_processed = 0
        total_encoded = 0

        for student in student_folders:
            student_path = os.path.join(DATASET_PATH, student)
            img_files = sorted([f for f in os.listdir(student_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

            for img_name in img_files:
                img_path = os.path.join(student_path, img_name)
                total_processed += 1
                try:
                    img = face_recognition.load_image_file(img_path)
                    locs = face_recognition.face_locations(img, number_of_times_to_upsample=1)
                    if not locs:
                        locs = face_recognition.face_locations(img, number_of_times_to_upsample=2)
                    if not locs:
                        locs = face_recognition.face_locations(img, model="cnn")

                    if locs:
                        encs = face_recognition.face_encodings(img, locs)
                        if encs:
                            new_encodings.append(encs[0])
                            new_names.append(student)
                            total_encoded += 1
                except Exception as e:
                    print(f"[FaceEngine] Failed to process {img_name} for {student}: {e}")

        # Save to disk
        with open(PKL_PATH, "wb") as f:
            pickle.dump((new_encodings, new_names), f)

        self.known_encodings = new_encodings
        self.known_names = new_names

        return {
            "status": "success",
            "total_students": len(student_folders),
            "total_images": total_processed,
            "total_encodings": total_encoded
        }

    def process_frame(
        self,
        frame: np.ndarray,
        on_attendance_callback=None,
        require_liveness: bool = True
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Detect and recognize faces in frame, check eye-blink liveness, and return detections with normalized coordinates."""
        h, w = frame.shape[:2]
        
        # Optimize size: target ~480px width for fast, lag-free HOG face detection
        if w > 480:
            scale = 480.0 / w
            small_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        else:
            small_frame = frame

        sh, sw = small_frame.shape[:2]
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        # Extract facial landmarks for eye-blink calculation (Liveness Detection)
        landmarks_list = []
        if face_locations:
            try:
                landmarks_list = face_recognition.face_landmarks(rgb_small, face_locations)
            except Exception:
                landmarks_list = []

        detections = []
        now_ts = datetime.now().timestamp()

        for idx, (face_encoding, (top, right, bottom, left)) in enumerate(zip(face_encodings, face_locations)):
            name = "UNKNOWN"
            confidence = 0
            is_recognized = False

            if len(self.known_encodings) > 0:
                face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
                best_match_idx = np.argmin(face_distances)
                min_dist = face_distances[best_match_idx]

                if min_dist < self.match_threshold:
                    name = self.known_names[best_match_idx]
                    confidence = int((1.0 - min_dist) * 100)
                    is_recognized = True

            # Calculate Eye Aspect Ratio (EAR)
            avg_ear = 0.30
            if idx < len(landmarks_list):
                lm = landmarks_list[idx]
                if "left_eye" in lm and "right_eye" in lm:
                    left_ear = calculate_ear(lm["left_eye"])
                    right_ear = calculate_ear(lm["right_eye"])
                    avg_ear = (left_ear + right_ear) / 2.0

            # Liveness state machine per person
            tracker_key = name if is_recognized else f"face_{idx}"
            if tracker_key not in self.blink_tracker:
                self.blink_tracker[tracker_key] = {
                    "state": "OPEN",
                    "has_blinked": False,
                    "last_seen": now_ts,
                    "ear_history": [avg_ear]
                }

            tracker = self.blink_tracker[tracker_key]
            # Reset stale tracker if not seen for > 10 seconds
            if (now_ts - tracker.get("last_seen", now_ts)) > 10.0:
                tracker["has_blinked"] = False
                tracker["state"] = "OPEN"
                tracker["ear_history"] = []

            tracker["last_seen"] = now_ts
            tracker["ear_history"].append(avg_ear)
            if len(tracker["ear_history"]) > 10:
                tracker["ear_history"].pop(0)

            # Blink transition logic:
            # EAR < 0.22 denotes eye closure; EAR >= 0.23 afterwards denotes eye reopened
            if tracker["state"] == "OPEN" and avg_ear < 0.22:
                tracker["state"] = "CLOSING"
            elif tracker["state"] == "CLOSING" and avg_ear >= 0.23:
                tracker["state"] = "OPEN"
                tracker["has_blinked"] = True

            has_blinked = tracker["has_blinked"]
            is_live = (not require_liveness) or has_blinked

            # Trigger attendance callback ONLY if face is recognized AND real person liveness verified!
            if is_recognized and is_live:
                if on_attendance_callback:
                    on_attendance_callback(name, confidence)

            detections.append({
                "name": name,
                "confidence": confidence,
                "is_recognized": is_recognized,
                "is_live": is_live,
                "has_blinked": has_blinked,
                "ear": round(avg_ear, 2),
                "box": {
                    "top": top / sh,
                    "bottom": bottom / sh,
                    "left": left / sw,
                    "right": right / sw
                }
            })

            # Draw visual indicators on frame
            orig_top = int(top * (h / sh))
            orig_bottom = int(bottom * (h / sh))
            orig_left = int(left * (w / sw))
            orig_right = int(right * (w / sw))

            if is_recognized:
                box_color = (0, 220, 0) if is_live else (0, 165, 255)  # Green if live, Orange if blink needed
                label = f"{name} ({confidence}%)" if is_live else f"{name} [Blink To Verify]"
            else:
                box_color = (0, 0, 230)  # Red
                label = "UNKNOWN"

            # Bounding box
            cv2.rectangle(frame, (orig_left, orig_top), (orig_right, orig_bottom), box_color, 2)
            # Label background badge
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.65, 1)
            cv2.rectangle(frame, (orig_left, orig_bottom - lh - 12), (orig_left + lw + 12, orig_bottom), box_color, cv2.FILLED)
            cv2.putText(frame, label, (orig_left + 6, orig_bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)

        return frame, detections

    def get_camera(self):
        """Open or return camera instance."""
        if self.camera is None or not self.camera.isOpened():
            self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.camera.isOpened():
                self.camera = cv2.VideoCapture(0)
        return self.camera

    def release_camera(self):
        """Release camera hardware."""
        if self.camera is not None and self.camera.isOpened():
            self.camera.release()
        self.camera = None

    def generate_mjpeg_stream(self, on_attendance_callback=None):
        """Generator yielding MJPEG multipart video frames for web streaming."""
        cam = self.get_camera()
        process_toggle = True

        while True:
            if cam is None or not cam.isOpened():
                break

            ret, frame = cam.read()
            if not ret:
                break

            if process_toggle:
                frame, detections = self.process_frame(frame, on_attendance_callback)
            process_toggle = not process_toggle

            # Encode frame to JPEG
            ret, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ret:
                continue

            frame_bytes = jpeg.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Global Singleton FaceEngine instance
face_engine = FaceEngine()
