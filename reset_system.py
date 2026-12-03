import os
import shutil
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
PKL_FILE = os.path.join(BASE_DIR, "encoded_faces.pkl")
ATTENDANCE_FILES = [
    os.path.join(BASE_DIR, "Attendance.csv"),
    os.path.join(BASE_DIR, "attendance.csv")
]

print("==================================================")
print("     🔄 RESETTING SMART ATTENDANCE SYSTEM       ")
print("==================================================")

# 1. Clear Dataset
if os.path.exists(DATASET_DIR):
    for item in os.listdir(DATASET_DIR):
        item_path = os.path.join(DATASET_DIR, item)
        if os.path.isdir(item_path):
            shutil.rmtree(item_path)
            print(f"🗑️ Deleted student folder: dataset/{item}")
        elif os.path.isfile(item_path):
            os.remove(item_path)
            print(f"🗑️ Deleted file: dataset/{item}")
else:
    os.makedirs(DATASET_DIR, exist_ok=True)
print("✅ Dataset folder is now clean & empty.")

# 2. Delete Trained Model (encoded_faces.pkl)
if os.path.exists(PKL_FILE):
    os.remove(PKL_FILE)
    print("✅ Old model (encoded_faces.pkl) removed.")
else:
    print("ℹ️ No old model found.")

# 3. Reset Attendance CSV
for att_path in ATTENDANCE_FILES:
    if os.path.exists(att_path):
        os.remove(att_path)

# Create fresh empty Attendance.csv with headers
fresh_csv = os.path.join(BASE_DIR, "Attendance.csv")
pd.DataFrame(columns=["Name", "Time"]).to_csv(fresh_csv, index=False)
print("✅ Attendance.csv reset to blank with headers.")

print("==================================================")
print("🎉 SYSTEM RESET COMPLETE! Ready for fresh demo.")
print("Next steps in front of teacher:")
print("  1. python capture_faces.py")
print("  2. python train_faces.py")
print("  3. python recognize_attendance.py")
print("==================================================")
