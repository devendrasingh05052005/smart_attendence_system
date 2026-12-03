# 🎓 SmartAttend AI — Enterprise Biometric Attendance System

> **B.Tech Final Year (4th Year) Major Project**  
> An AI-powered, anti-spoofing facial recognition and academic attendance management platform built with **FastAPI**, **Dlib ResNet-34 (128-D Face Embeddings)**, **OpenCV**, **SQLAlchemy**, and **Tailwind CSS**.

---

## 📌 Overview

**SmartAttend AI** automates student attendance tracking while eliminating manual register overhead and proxy attendance. Instead of relying on static photos or basic scripts, the system runs as a full-stack web application featuring **Eye-Blink Liveness Detection (Anti-Spoofing)**, **Hybrid Campus Gate + Classroom Lecture Modes**, **Simultaneous Multi-Face Recognition**, **Multilingual Voice Greetings (English & Hindi)**, **Auto-Timetable Period Selection**, a **Student Self-Portal with Bunk/Eligibility Planner**, **Printable Monthly Attendance Registers**, and **Automated Defaulter Warnings**.

---

## ✨ Key Features

### 1. 🛡️ Anti-Spoofing & Liveness Detection (Eye-Blink Verification)
- Uses **68-point facial landmarks** (`face_recognition.face_landmarks`) to compute real-time **Eye Aspect Ratio (EAR)**:
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$
- Blocks photo/mobile-screen spoofing attempts by requiring a natural eye blink (`EAR < 0.22` followed by `EAR >= 0.23`) before marking attendance.
- Includes a live **Liveness: ON / OFF** toggle on the monitoring console for side-by-side demonstration.

### 2. 🏛️ Enterprise Hybrid Architecture (Gate Kiosk + Classroom Nodes)
- **Campus Gate Entry Mode (`CAMPUS_GATE`)**: Records daily campus check-ins at the main entrance terminal.
- **Classroom Lecture Mode (`CS801`–`CS804`)**: Records subject-wise attendance inside classrooms and labs, clearly tagging `Campus Gate Kiosk` vs `Classroom AI Camera` in audit logs.

### 3. 👥 Multi-Face Group Attendance & Anti-Duplicate Guard
- Detects and recognizes multiple faces in a single video frame simultaneously.
- Enforces `(student_id, date, course_code)` uniqueness in SQLite and maintains a session cache in the UI so standing in front of the camera never creates duplicate attendance rows or repeated alerts.

### 4. 🔊 Multilingual Smart Voice Greeting (`EN` / `HI` / `MUTE`)
- Announces attendance confirmation via the Web Speech API:
  - **English (`EN`)**: *"Welcome, \<Name\>! \<Course\> attendance marked."* (or *"Entry registered"* in Gate mode).
  - **Hindi (`HI`)**: *"Namaste \<Name\>! \<Course\> attendance darj ho gayi hai."*
  - **Chime Only (`MUTE`)**: Plays only the audio confirmation chime.

### 5. 🕒 Auto-Timetable Integration & End-of-Lecture Summary
- Automatically selects the active subject slot based on the system clock (`09:00–16:00`).
- **Finish Class** button opens an instant **Session Attendance Summary Modal** showing enrolled count, present/absent breakdown, percentage progress bar, absentee roll numbers, and 1-click **Share WhatsApp** summary copy.
- Supports **Faculty Manual Override** with official reasons (`Manual Override`, `OD - Official Duty`, `Sports Representation`, `Medical Approved`).

### 6. 📑 Official College Monthly Attendance Register (`/attendance/monthly`)
- Generates a day-by-day (`1`–`31`) monthly matrix (`P` / `A` / `Sun`) per subject with calculated attendance percentages and `Eligible` / `Shortage` status.
- Print-optimized layout with formal **Subject Faculty**, **Class Coordinator**, and **Head of Department (HOD)** signature blocks.

### 7. 🎓 Student Self-Service Portal (`/student-portal`)
- Students can look up their attendance using their Roll Number (e.g., `CS2026-001`).
- **Smart Bunk & Attendance Eligibility Planner**: Calculates either how many upcoming classes can be safely missed while staying $\ge 75\%$, or how many consecutive classes must be attended to recover from a shortage.
- **Future Projection Simulator**: Interactive slider to preview projected attendance % after attending the next 1–25 lectures.

### 8. 🚨 3-Tier Defaulter Registry & Parent Alerts (`/defaulters`)
- Categorizes students below the mandatory $75\%$ threshold into **Warning Zone** ($65\% - 74.9\%$) and **Critical Risk** ($< 65\%$).
- Includes 1-click **Email** notice dispatch, pre-filled **WhatsApp** parent warning links, **Broadcast Warning Alerts**, and printable official notices.

---

## 🏗️ System Architecture & Tech Stack

```
+-------------------------------------------------------------------+
|                     CLIENT PRESENTATION LAYER                     |
|   Tailwind CSS • HTML5 WebCam API • Chart.js • Web Speech API     |
+---------------------------------+---------------------------------+
                                  | HTTP / REST (JSON + Base64)
                                  v
+-------------------------------------------------------------------+
|                      FASTAPI ASYNC BACKEND                        |
|   JWT Auth (PBKDF2 HMAC SHA-256) • OpenAPI / Swagger UI (/docs)   |
+----------------+---------------------------------+----------------+
                 |                                 |
                 v                                 v
+---------------------------------+ +-------------------------------+
|       AI BIOMETRIC ENGINE       | |   RELATIONAL DATABASE (ORM)   |
| • Dlib ResNet-34 (128-D vectors)| | • Users (Admin / Faculty)     |
| • HOG + CNN Multi-tier Detector | | • Students & Course Catalog   |
| • 68-Landmark EAR Blink Check   | | • Attendance Audit Records    |
| • Euclidean Distance (τ = 0.50) | | • Monthly Matrix & Defaulters |
+---------------------------------+ +-------------------------------+
```

| Layer | Technologies |
|---|---|
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic |
| **AI / Computer Vision** | OpenCV, Dlib, `face_recognition` (ResNet-34), NumPy |
| **Database & ORM** | SQLite (`attendance.db`), SQLAlchemy |
| **Authentication** | PyJWT + RFC-7519 standard-library fallback, PBKDF2-HMAC-SHA256 |
| **Frontend** | Jinja2 Templates, Tailwind CSS, Chart.js, Lucide Icons, Web Speech API |

---

## 📂 Project Structure

```text
Smart-Attendance-System-using-Face-Recognition-AI-ML-/
├── backend/
│   ├── app.py                 # FastAPI routes, SSR views, REST APIs, seeding
│   ├── auth.py                # Password hashing & JWT cookie/bearer authentication
│   ├── database.py            # SQLite engine & SQLAlchemy session setup
│   ├── face_engine.py         # ResNet-34 recognition, EAR blink liveness, training
│   ├── models.py              # ORM models: User, Student, Course, AttendanceRecord
│   └── schemas.py             # Pydantic request/response schemas
├── frontend/
│   └── templates/
│       ├── base.html          # Shared layout, sidebar navigation, toast alerts
│       ├── login.html         # Faculty/Admin login portal
│       ├── dashboard.html     # KPI cards & Chart.js analytics dashboard
│       ├── live_camera.html   # Live webcam monitor, Hybrid mode, Blink check, Voice
│       ├── register_face.html # Multi-angle webcam student enrollment & retraining
│       ├── students.html      # Student directory & attendance percentages
│       ├── courses.html       # Subject/course management
│       ├── attendance.html    # Audit logs with quick preset filters & CSV export
│       ├── monthly_sheet.html # Printable 31-day college register matrix
│       ├── defaulters.html    # 3-tier <75% defaulter registry & WhatsApp/Email alerts
│       └── student_portal.html# Student lookup, Bunk Planner & Projection Simulator
├── capture_faces.py           # CLI tool for webcam face dataset capture
├── train_faces.py             # CLI tool to encode faces into encoded_faces.pkl
├── recognize_attendance.py    # CLI OpenCV real-time attendance window
├── mark_attendance.py         # CLI CSV attendance helper
├── reset_system.py            # Utility to reset dataset, model & attendance for demos
├── run_server.py              # Smart server launcher (auto-detects venv, opens browser)
├── start_website.bat          # 1-click Windows batch launcher
├── demo.bat                   # Interactive CLI + Web demo menu
├── requirements.txt           # Python dependencies
├── MAJOR_PROJECT_DOCUMENTATION.md # Detailed academic report & viva Q&A
└── README.md
```

---

## 🚀 Installation & Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/devendrasingh05052005/smart_attendence_system.git
cd smart_attendence_system
```

### 2. Create & Activate Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies
> **Note (Windows):** Installing `dlib` requires CMake (`cmake`) and Visual C++ Build Tools (or a prebuilt `dlib` wheel matching your Python version).
```powershell
pip install -r requirements.txt
```

### 4. Run the Application
```powershell
python run_server.py
```
Or on Windows, simply double-click **`start_website.bat`** (or **`demo.bat`** for the interactive menu).

---

## 🌐 Application URLs & Default Access

Once the server starts on `http://localhost:8000`:

| Page / Endpoint | URL | Access |
|---|---|---|
| **Admin / Faculty Login** | `http://localhost:8000/login` | Default: `admin` / `admin123` |
| **Executive Dashboard** | `http://localhost:8000/dashboard` | Authenticated |
| **Live AI Camera Monitor** | `http://localhost:8000/live` | Authenticated |
| **Register New Student Face** | `http://localhost:8000/students/register` | Authenticated |
| **Attendance Audit Logs** | `http://localhost:8000/attendance` | Authenticated |
| **Monthly College Register** | `http://localhost:8000/attendance/monthly` | Authenticated |
| **Defaulters (<75%) & Alerts** | `http://localhost:8000/defaulters` | Authenticated |
| **Student Self-Service Portal** | `http://localhost:8000/student-portal` | Public (Roll No lookup) |
| **Interactive Swagger API Docs** | `http://localhost:8000/docs` | Public |

---

## 🧪 CLI Demo & Reset Utilities

For quick classroom/viva resets or standalone OpenCV demos:

- **Launch Interactive Menu**: `demo.bat`
- **Reset Demo Data & Model**: `python reset_system.py`
- **Capture Faces via CLI**: `python capture_faces.py`
- **Retrain Face Encodings**: `python train_faces.py`
- **Run Standalone OpenCV Recognizer**: `python recognize_attendance.py`

For mathematical derivations (Triplet Loss, Euclidean Distance threshold $\tau = 0.50$, 68-landmark affine alignment) and viva preparation questions, see [MAJOR_PROJECT_DOCUMENTATION.md](MAJOR_PROJECT_DOCUMENTATION.md).

---

## 👨‍💻 Author

**Devendra Singh**  
B.Tech Final Year — Computer Science & Engineering  
GitHub: [@devendrasingh05052005](https://github.com/devendrasingh05052005)

---

## 📜 License

This project is developed for academic and educational purposes.
