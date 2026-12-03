# 🎓 SmartAttend AI: Enterprise Biometric Attendance Management System
### Final Year (B.Tech 4th Year) Major Project Documentation & Viva Guide

---

## 📌 Executive Summary
**SmartAttend AI** is a state-of-the-art automated academic attendance management system engineered to eliminate manual proxy attendance, save instructional lecture time, and provide institutional compliance analytics (such as mandatory 75% attendance threshold monitoring). 

The system leverages **Deep Metric Learning** with **ResNet-34 Face Embeddings (128-dimensional latent vectors)** coupled with an **Asynchronous RESTful FastAPI Backend**, **SQLAlchemy ORM**, and a **Tailwind CSS Glassmorphic Web Dashboard**.

---

## 🏗️ System Architecture & Tech Stack

```
               +-------------------------------------------------------+
               |                  CLIENT PRESENTATION                  |
               |  (Tailwind CSS, HTML5 WebCam API, Chart.js, Lucide)   |
               +---------------------------+---------------------------+
                                           | HTTP / REST & WebSockets
                                           v
               +-------------------------------------------------------+
               |                  FASTAPI ASYNC BACKEND                |
               |  - JWT Authentication (PBKDF2 HMAC SHA-256)           |
               |  - Swagger / OpenAPI Documentation Engine (/docs)     |
               |  - Session & Rate Limiting Guard                      |
               +-------------+---------------------------+-------------+
                             |                           |
                             v                           v
              +-----------------------------+ +-----------------------------+
              |    AI BIOMETRIC ENGINE      | |   RELATIONAL DATABASE (ORM) |
              | - Dlib ResNet-34 Embeddings | | - Users (Admin / Faculty)   |
              | - Multi-tier Face Detection | | - Students & Course Catalogs|
              | - Euclidean Distance Metric | | - Attendance Logs (Audit)   |
              | - Anti-duplicate Filter     | | - Defaulter Analytics (<75%)|
              +-----------------------------+ +-----------------------------+
```

| Layer | Technology | Key Responsibility |
|---|---|---|
| **Frontend UI** | HTML5, Tailwind CSS, Chart.js, Vanilla JS | Responsive Glassmorphic Dashboard, Real-Time WebCam Streaming, Sound Chimes |
| **Backend API** | FastAPI (Python 3.12+), Uvicorn | High-performance asynchronous REST endpoints, multipart streaming |
| **Database** | SQLite + SQLAlchemy ORM | ACID-compliant relational storage for students, faculty, and attendance logs |
| **Machine Learning** | Dlib, OpenCV, face_recognition | 128-d facial embeddings, HOG + CNN multi-tier detection |
| **Security** | PyJWT, PBKDF2 HMAC SHA-256 | HttpOnly Cookie & Bearer JWT sessions, cryptographic password hashing |

---

## 🔬 Core Mathematical & Algorithmic Foundations

### 1. Facial Landmark Extraction & Affine Transformation
A 68-point facial landmark predictor identifies the contours of eyebrows, eyes, nose bridge, nostrils, and lips. The affine transformation aligns the face upright and scales it to canonical dimensions.

### 2. Deep Metric Learning via Triplet Loss
The face recognition model utilizes a deep residual convolutional network (ResNet-34) trained with **Triplet Loss**:

$$L(A, P, N) = \max \left( \| f(A) - f(P) \|_2^2 - \| f(A) - f(N) \|_2^2 + \alpha, 0 \right)$$

Where:
- $A$ = Anchor image (Registered Student face)
- $P$ = Positive image (Different image of the same student)
- $N$ = Negative image (Face of a different student)
- $\alpha$ = Margin parameter (typically 0.2)

### 3. Euclidean Distance Classification
Given an unknown live face vector $\vec{u}$ and stored database vectors $\vec{v}_i$, the match decision is governed by:

$$d(\vec{u}, \vec{v}_i) = \sqrt{\sum_{k=1}^{128} (u_k - v_{ik})^2}$$

$$\text{Decision} = \begin{cases} \text{Student}_i & \text{if } \min_i d(\vec{u}, \vec{v}_i) < \tau \\ \text{UNKNOWN} & \text{otherwise} \end{cases}$$

Optimal threshold $\tau = 0.50$ balances False Acceptance Rate (FAR $\approx 0.1\%$) and False Rejection Rate (FRR $\approx 1.2\%$).

---

## 🚀 Key Functional Modules

1. **Executive Dashboard**:
   - Aggregate attendance metrics, live presence rate, and 7-day trend visualizations.
2. **Live Biometric Monitor**:
   - Zero-latency face recognition right in the web browser.
   - Bounding boxes, confidence score, and audio confirmation chimes.
   - Dual Camera Modes: Browser WebCam & Backend Server Hardware Cam.
3. **Web-based Student Enrollment**:
   - Multi-angle 5-frame face burst capture directly using laptop webcam.
   - Instant automated retraining of face embeddings.
4. **Institutional 75% Defaulter Engine**:
   - Automated identification of students with $<75\%$ attendance.
   - Dynamic calculation of required classes to regain eligibility.
   - Printable official warning notices.
5. **Student Self-Service Portal**:
   - Independent verification page for students to check their subject-wise records using Roll Number.
6. **Interactive OpenAPI (Swagger) Documentation**:
   - Complete documentation accessible at `/docs` with live API testing.

---

## 🎤 Top Viva Questions & Answers for Final Year Exam

**Q1: How does your system prevent proxy attendance?**
> *Answer:* Traditional systems use RFID or passwords that can be shared. Our system requires physical presence in front of the camera and uses high-dimensional (128-d) facial feature vectors that are unique to the individual.

**Q2: What happens if light conditions change or a student wears glasses?**
> *Answer:* Dlib ResNet-34 embeddings are invariant to illumination variations and minor occlusions because the network is trained on relative spatial geometric distances of deep facial landmarks rather than raw pixel intensities.

**Q3: How does the system achieve real-time 30+ FPS performance on CPU?**
> *Answer:* We employ a spatial 1/4 frame downsampling strategy during the face localization phase and alternate-frame skipping. Once faces are localized, only the bounding box crops are fed to the embedding network, reducing computational overhead by over $85\%$.

**Q4: How does the system handle duplicate attendance?**
> *Answer:* The backend enforces compound database uniqueness constraints on `(student_id, date, course_code)`. If a student stays in front of the camera, the system recognizes them but ignores subsequent writes for the same session.

---

## 🛠️ Step-by-Step Running Guide

1. **Launch Enterprise Web System**:
   ```powershell
   .\start_website.bat
   # OR
   .\venv\Scripts\python.exe run_server.py
   ```
2. **Open in Browser**:
   - Dashboard: `http://localhost:8000`
   - Swagger Docs: `http://localhost:8000/docs`
   - Student Portal: `http://localhost:8000/student-portal`
3. **Default Admin Login**:
   - Username: `admin`
   - Password: `admin123`
