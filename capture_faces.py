import cv2
import os
import time
import face_recognition

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Ask for student name
student_name = input("Enter student name: ").strip()
if not student_name:
    print("Invalid student name. Exiting.")
    exit(1)

path = os.path.join(BASE_DIR, "dataset", student_name)

# Create folder if not exists
os.makedirs(path, exist_ok=True)

# Count existing images
existing_images = len([name for name in os.listdir(path) if os.path.isfile(os.path.join(path, name))])
count = existing_images
MAX_IMAGES = 20
target_total = existing_images + MAX_IMAGES

# Open webcam with DirectShow backend for Windows, fallback to default if needed
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access camera. Please check camera permissions and close any other apps using it.")
    exit(1)

print(f"\n=======================================================")
print(f"Capturing {MAX_IMAGES} images for '{student_name}'...")
print("Instructions:")
print(" - Look straight at the camera.")
print(" - Slightly tilt/move your head between shots for better dataset variety.")
print(" - Press 'q' anytime to stop early.")
print(f"=======================================================\n")

last_capture_time = 0
cooldown_seconds = 0.35  # Short pause between captures to get varied angles

while count < target_total:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera.")
        break

    # Downscale frame for fast real-time face detection
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small)
    num_faces = len(face_locations)
    current_time = time.time()

    # Visual feedback banner at top
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (30, 30, 30), -1)

    if num_faces == 1:
        top, right, bottom, left = [c * 2 for c in face_locations[0]]
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Check cooldown before saving next frame
        if current_time - last_capture_time >= cooldown_seconds:
            file_name = os.path.join(path, f"img{count}.jpg")
            # Save original resolution frame without aspect ratio distortion
            cv2.imwrite(file_name, frame)
            count += 1
            last_capture_time = current_time
            print(f"[{count - existing_images}/{MAX_IMAGES}] Saved {file_name}")

        status_text = f"Capturing: {count - existing_images}/{MAX_IMAGES} - Keep facing camera"
        status_color = (0, 255, 0)
    elif num_faces == 0:
        status_text = "No face detected! Look directly at camera"
        status_color = (0, 165, 255)
    else:
        status_text = f"Multiple faces detected ({num_faces})! Only 1 person allowed"
        status_color = (0, 0, 255)

    cv2.putText(frame, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    # Show live capture window
    cv2.imshow(f"Capturing Faces for {student_name} - Press 'q' to Quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Capture cancelled by user.")
        break

cap.release()
cv2.destroyAllWindows()

saved_now = count - existing_images
print(f"\n=======================================================")
print(f"Capture finished for '{student_name}'.")
print(f"Images captured in this session: {saved_now}")
print(f"Total dataset images for '{student_name}': {count}")
if saved_now > 0:
    print("-> Next step: Run 'python train_faces.py' to update trained encodings.")
print(f"=======================================================\n")
