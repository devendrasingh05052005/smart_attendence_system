import face_recognition
import os
import pickle
import numpy as np

# Path to dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "dataset")

encoded_faces = []
classNames = []

if not os.path.exists(dataset_path):
    print(f"Error: Dataset directory not found at {dataset_path}")
    exit(1)

students = sorted([s for s in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, s))])

if not students:
    print("No student folders found in dataset directory!")
    exit(1)

print(f"Found {len(students)} student(s): {', '.join(students)}")
print("Encoding faces... Please wait.")

for idx, student in enumerate(students, 1):
    student_path = os.path.join(dataset_path, student)
    img_files = sorted([f for f in os.listdir(student_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    encoded_count = 0
    for img_name in img_files:
        img_path = os.path.join(student_path, img_name)
        
        try:
            # face_recognition.load_image_file loads directly as RGB
            img = face_recognition.load_image_file(img_path)
            
            # Step 1: Fast HOG detector (upsample=1)
            locs = face_recognition.face_locations(img, number_of_times_to_upsample=1)
            
            # Step 2: If face is small, try HOG with upsample=2
            if not locs:
                locs = face_recognition.face_locations(img, number_of_times_to_upsample=2)
            
            # Step 3: Fallback to CNN detector for challenging/small faces
            if not locs:
                locs = face_recognition.face_locations(img, model="cnn")
                
            if locs:
                encs = face_recognition.face_encodings(img, locs)
                if encs:
                    # Append encoding and name simultaneously to guarantee 1:1 synchronization
                    encoded_faces.append(encs[0])
                    classNames.append(student)
                    encoded_count += 1
        except Exception as e:
            print(f"  Warning: Could not process {img_name} for {student}: {e}")
            
    print(f"[{idx}/{len(students)}] {student}: {encoded_count}/{len(img_files)} images encoded successfully")

pkl_path = os.path.join(BASE_DIR, "encoded_faces.pkl")

# Save encodings and names
with open(pkl_path, "wb") as f:
    pickle.dump((encoded_faces, classNames), f)

print(f"\nEncoding complete!")
print(f"Total faces encoded: {len(encoded_faces)}")
print(f"Total class names:   {len(classNames)}")
print(f"Saved successfully to: {pkl_path}")
