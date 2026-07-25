# 📷 Smart Attendance System using Face Recognition (AI & ML)

An AI-powered Smart Attendance System that automates attendance marking using real-time face recognition. The system detects and recognizes registered users through a webcam and automatically records attendance with date and time, eliminating manual attendance processes.

---

## 📖 Overview

The Smart Attendance System uses Computer Vision and Machine Learning techniques to identify individuals from a live camera feed. Once a registered face is recognized, the system automatically marks attendance and stores the attendance record with the current date and time.

This project demonstrates the practical application of Artificial Intelligence in educational institutions, offices, and secure access systems.

---

## ✨ Features

- 🎥 Real-time Face Detection
- 😊 Face Recognition using AI & ML
- 👤 Register New Faces
- 🧠 Face Encoding and Model Training
- 📝 Automatic Attendance Recording
- 📅 Date & Time Logging
- 📂 Attendance Record Storage
- ⚡ Fast and Contactless Attendance System

---

# 🛠 Technologies Used

| Category | Technology |
|----------|------------|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Machine Learning | Face Recognition |
| Data Storage | Pickle (.pkl) |
| IDE | VS Code / PyCharm |

---

# 📂 Project Structure

```
Smart-Attendance-System/

│── app.py                    # Main application
│── capture_faces.py          # Capture face dataset
│── train_faces.py            # Train and encode faces
│── recognize_attendance.py   # Face recognition & attendance
│── mark_attendance.py        # Attendance logging
│── encoded_faces.pkl         # Trained face encodings
│── README.md
```

---

# ⚙ System Workflow

```
          Start
             │
             ▼
      Capture Face Images
             │
             ▼
      Train Face Dataset
             │
             ▼
   Generate Face Encodings
             │
             ▼
     Open Live Camera
             │
             ▼
      Detect Human Face
             │
             ▼
     Compare Face Encoding
        │            │
     Match        No Match
        │            │
        ▼            ▼
Mark Attendance   Unknown Person
        │
        ▼
 Save Date & Time
        │
        ▼
        End
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/ppraveenhalingali/Smart-Attendance-System-using-Face-Recognition-AI-ML-.git
```

Move into the project directory

```bash
cd Smart-Attendance-System-using-Face-Recognition-AI-ML-
```

Install dependencies

```bash
pip install opencv-python
pip install face_recognition
pip install numpy
pip install pandas
```

---

# ▶️ How to Run

### Step 1

Capture face images

```bash
python capture_faces.py
```

---

### Step 2

Train the model

```bash
python train_faces.py
```

---

### Step 3

Run the attendance system

```bash
python recognize_attendance.py
```

---

### Step 4

Attendance is automatically recorded whenever a registered face is recognized.

---

# 📊 Workflow

### Face Registration

- Capture multiple images of each user.
- Store images for training.

↓

### Face Training

- Extract facial features.
- Generate face encodings.
- Save encodings into `encoded_faces.pkl`.

↓

### Face Recognition

- Start webcam.
- Detect faces.
- Compare with stored encodings.

↓

### Attendance

If a face matches,

- Name is identified.
- Attendance is marked automatically.
- Date and time are recorded.

---

# 🎯 Applications

- Colleges
- Schools
- Offices
- Employee Attendance
- Laboratories
- Smart Classrooms
- Secure Entry Systems

---

# 📈 Advantages

- Contactless Attendance
- Reduces Human Errors
- Saves Time
- Improves Accuracy
- Easy to Use
- Low Cost Solution

---

# 🔮 Future Enhancements

- GUI Dashboard
- Database Integration (MySQL/Firebase)
- Email Notifications
- Cloud Storage
- Mobile Application
- Multiple Camera Support
- Anti-Spoofing Detection
- Attendance Analytics Dashboard

---

# 📸 Screenshots

Add screenshots here.

```
Images/

├── Face_Detection.png
├── Face_Recognition.png
├── Attendance_Output.png
└── Training_Process.png
```

---

# 👨‍💻 Author

**Praveen H**

Electronics and Communication Engineering

### Interests

- Embedded Systems
- Artificial Intelligence
- Machine Learning
- Computer Vision
- Raspberry Pi
- STM32
- IoT

GitHub:
https://github.com/ppraveenhalingali

LinkedIn:
(Add your LinkedIn profile)

---

# ⭐ Support

If you found this project useful, please consider giving it a ⭐ Star.

It motivates me to build more AI, Embedded Systems, and IoT projects.

---

# 📜 License

This project is intended for educational and learning purposes.
