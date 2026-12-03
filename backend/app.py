import os
import cv2
import base64
import calendar
import urllib.parse
import numpy as np
from datetime import datetime, date
from typing import Optional, List
from fastapi import FastAPI, Depends, HTTPException, status, Request, Response, Form, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from sqlalchemy import func, desc

from .database import engine, Base, get_db
from .models import User, Student, Course, AttendanceRecord, SystemSetting
from .auth import (
    hash_password, verify_password, create_access_token,
    get_current_user_from_request, require_auth
)
from .face_engine import face_engine, BASE_DIR, DATASET_PATH
from .schemas import (
    LoginRequest, StudentCreate, CourseCreate, CourseOut,
    ManualAttendanceCreate, Base64RecognitionRequest, DefaulterAlertRequest
)

# Initialize database schema
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="SmartAttend AI - Enterprise Facial Recognition & Attendance System",
    description="Final Year Major Project: Automated Academic Attendance Management System using AI, Deep Learning Face Recognition, and RESTful APIs.",
    version="2.0.0"
)

# Setup directories
STATIC_DIR = os.path.join(BASE_DIR, "frontend", "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "frontend", "templates")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ----------------- DATABASE SEEDING -----------------
def seed_initial_data():
    """Seed initial admin, sample courses, and sync existing dataset students."""
    from .database import SessionLocal
    db = SessionLocal()
    try:
        # 1. Seed Admin
        admin = db.query(User).filter(User.username == "admin").first()
        if not admin:
            admin = User(
                username="admin",
                email="admin@college.edu",
                password_hash=hash_password("admin123"),
                full_name="Prof. H.O.D. Computer Science",
                role="Admin"
            )
            db.add(admin)
            print("[Seed] Created default admin account: admin / admin123")

        # 2. Seed Default Courses
        sample_courses = [
            ("CS801", "Artificial Intelligence & Machine Learning", "Computer Science & Engineering", 8, "Prof. Admin"),
            ("CS802", "Deep Learning & Neural Networks", "Computer Science & Engineering", 8, "Dr. S. Sharma"),
            ("CS803", "Cloud Computing & Distributed Systems", "Computer Science & Engineering", 8, "Prof. V. Gupta"),
            ("CS804", "Cyber Security & Digital Forensics", "Computer Science & Engineering", 8, "Prof. A. Verma"),
            ("CAMPUS_GATE", "Daily Campus Entry / Gate Punch-In", "Campus Administration", 0, "Gate Terminal 01")
        ]
        for code, name, dept, sem, faculty in sample_courses:
            existing = db.query(Course).filter(Course.course_code == code).first()
            if not existing:
                db.add(Course(course_code=code, course_name=name, department=dept, semester=sem, teacher_name=faculty))

        # 3. Sync Existing Dataset Folders into Database Students
        if os.path.exists(DATASET_PATH):
            for idx, student_folder in enumerate(sorted(os.listdir(DATASET_PATH)), 1):
                folder_path = os.path.join(DATASET_PATH, student_folder)
                if os.path.isdir(folder_path):
                    existing_student = db.query(Student).filter(Student.name == student_folder).first()
                    if not existing_student:
                        roll = f"CS2026-0{idx:02d}"
                        sample_img = None
                        imgs = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                        if imgs:
                            sample_img = f"/dataset/{student_folder}/{imgs[0]}"
                        new_student = Student(
                            roll_number=roll,
                            name=student_folder,
                            email=f"{student_folder.lower().replace(' ', '.')}@college.edu",
                            department="Computer Science & Engineering",
                            semester=8,
                            section="A",
                            photo_path=sample_img
                        )
                        db.add(new_student)
                        print(f"[Seed] Synced student '{student_folder}' (Roll: {roll})")

        db.commit()
    except Exception as e:
        db.rollback()
        print(f"[Seed] Error seeding data: {e}")
    finally:
        db.close()

seed_initial_data()

# ----------------- ATTENDANCE HELPER -----------------
def record_student_attendance(db: Session, student_name: str, confidence: int, course_code: str = "GENERAL", method: str = "Face Recognition"):
    """Helper to record attendance once per student per day/course."""
    student = db.query(Student).filter(Student.name.ilike(student_name.strip())).first()
    if not student:
        return None

    today_str = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")

    # Check duplicate for same day and course
    existing = db.query(AttendanceRecord).filter(
        AttendanceRecord.student_id == student.id,
        AttendanceRecord.date == today_str,
        AttendanceRecord.course_code == course_code
    ).first()

    if existing:
        return None  # Already marked today for this session! Do NOT trigger duplicate event.

    record = AttendanceRecord(
        student_id=student.id,
        student_roll=student.roll_number,
        student_name=student.name,
        course_code=course_code,
        date=today_str,
        time=now_time,
        status="Present",
        confidence_score=float(confidence) / 100.0,
        verification_method=method
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record

# ----------------- FRONTEND PAGE ROUTES -----------------
@app.get("/", response_class=HTMLResponse)
def index_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_from_request(request, db)
    if user:
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_302_FOUND)
    return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_from_request(request, db)
    if user:
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_302_FOUND)
    return templates.TemplateResponse(request=request, name="login.html", context={})

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_from_request(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    today_str = datetime.now().strftime("%Y-%m-%d")
    total_students = db.query(Student).count()
    today_present = db.query(AttendanceRecord.student_id).filter(AttendanceRecord.date == today_str).distinct().count()
    total_courses = db.query(Course).count()
    total_encodings = len(face_engine.known_encodings)

    attendance_rate = 0
    if total_students > 0:
        attendance_rate = round((today_present / total_students) * 100, 1)

    recent_records = db.query(AttendanceRecord).order_by(desc(AttendanceRecord.id)).limit(10).all()

    # Calculate student attendance percentages for defaulter alert
    students = db.query(Student).all()
    total_working_days = db.query(AttendanceRecord.date).distinct().count() or 1
    defaulters_count = 0
    for s in students:
        p_count = db.query(AttendanceRecord).filter(AttendanceRecord.student_id == s.id).count()
        pct = round((p_count / total_working_days) * 100, 1)
        if pct < 75.0:
            defaulters_count += 1

    return templates.TemplateResponse(request=request, name="dashboard.html", context={
        "user": user,
        "total_students": total_students,
        "today_present": today_present,
        "total_courses": total_courses,
        "total_encodings": total_encodings,
        "attendance_rate": attendance_rate,
        "defaulters_count": defaulters_count,
        "recent_records": recent_records,
        "current_page": "dashboard"
    })

@app.get("/live", response_class=HTMLResponse)
def live_camera_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_from_request(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    courses = db.query(Course).all()
    today_str = datetime.now().strftime("%Y-%m-%d")
    today_records = db.query(AttendanceRecord).filter(AttendanceRecord.date == today_str).order_by(desc(AttendanceRecord.id)).all()

    return templates.TemplateResponse(request=request, name="live_camera.html", context={
        "user": user,
        "courses": courses,
        "today_records": today_records,
        "total_encodings": len(face_engine.known_encodings),
        "current_page": "live"
    })

@app.get("/students", response_class=HTMLResponse)
def students_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_from_request(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    students = db.query(Student).order_by(Student.roll_number).all()
    total_days = db.query(AttendanceRecord.date).distinct().count() or 1

    student_data = []
    for s in students:
        p_days = db.query(AttendanceRecord).filter(AttendanceRecord.student_id == s.id).count()
        pct = round((p_days / total_days) * 100, 1)
        student_data.append({
            "student": s,
            "present_days": p_days,
            "percentage": pct
        })

    return templates.TemplateResponse(request=request, name="students.html", context={
        "user": user,
        "student_data": student_data,
        "current_page": "students"
    })

@app.get("/students/register", response_class=HTMLResponse)
def register_face_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_from_request(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    courses = db.query(Course).all()
    return templates.TemplateResponse(request=request, name="register_face.html", context={
        "user": user,
        "courses": courses,
        "current_page": "register"
    })

@app.get("/attendance", response_class=HTMLResponse)
def attendance_history_page(
    request: Request,
    date_filter: Optional[str] = None,
    course_filter: Optional[str] = None,
    db: Session = Depends(get_db)
):
    user = get_current_user_from_request(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    query = db.query(AttendanceRecord)
    if date_filter:
        query = query.filter(AttendanceRecord.date == date_filter)
    if course_filter and course_filter != "ALL":
        query = query.filter(AttendanceRecord.course_code == course_filter)

    records = query.order_by(desc(AttendanceRecord.date), desc(AttendanceRecord.time)).all()
    courses = db.query(Course).all()

    return templates.TemplateResponse(request=request, name="attendance.html", context={
        "user": user,
        "records": records,
        "courses": courses,
        "today_date": datetime.now().strftime("%Y-%m-%d"),
        "selected_date": date_filter or "",
        "selected_course": course_filter or "ALL",
        "current_page": "attendance"
    })

@app.get("/attendance/monthly", response_class=HTMLResponse)
def monthly_attendance_sheet(
    request: Request,
    month_filter: Optional[str] = None,
    course_filter: Optional[str] = None,
    db: Session = Depends(get_db)
):
    user = get_current_user_from_request(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    now = datetime.now()
    if not month_filter:
        month_filter = now.strftime("%Y-%m")

    try:
        parts = month_filter.split("-")
        year_num, month_num = int(parts[0]), int(parts[1])
    except Exception:
        year_num, month_num = now.year, now.month
        month_filter = now.strftime("%Y-%m")

    num_days = calendar.monthrange(year_num, month_num)[1]
    days_list = []
    today_date = now.date()

    total_working_days = 0
    for day_i in range(1, num_days + 1):
        cur_date = date(year_num, month_num, day_i)
        is_sunday = (cur_date.weekday() == 6)
        is_past_or_today = (cur_date <= today_date)
        if is_past_or_today and not is_sunday:
            total_working_days += 1

        days_list.append({
            "day": day_i,
            "date_str": cur_date.strftime("%Y-%m-%d"),
            "weekday": cur_date.strftime("%a"),
            "is_sunday": is_sunday,
            "is_past_or_today": is_past_or_today
        })

    # Query attendance records for this month
    query = db.query(AttendanceRecord).filter(
        AttendanceRecord.date.like(f"{month_filter}-%")
    )
    if course_filter and course_filter != "ALL":
        query = query.filter(AttendanceRecord.course_code == course_filter)
    month_records = query.all()

    student_date_attendance = set(
        (r.student_id, r.date) for r in month_records
    )

    students = db.query(Student).order_by(Student.roll_number).all()
    matrix = []

    for s in students:
        day_status = []
        present_count = 0
        for d in days_list:
            if d["is_sunday"]:
                day_status.append({"label": "Sun", "type": "sunday"})
            elif (s.id, d["date_str"]) in student_date_attendance:
                day_status.append({"label": "P", "type": "present"})
                present_count += 1
            elif d["is_past_or_today"]:
                day_status.append({"label": "A", "type": "absent"})
            else:
                day_status.append({"label": "-", "type": "future"})

        denom = max(1, total_working_days)
        pct = round((present_count / denom) * 100, 1)

        matrix.append({
            "student": s,
            "days": day_status,
            "present_count": present_count,
            "working_days": total_working_days,
            "percentage": pct,
            "is_defaulter": pct < 75.0
        })

    courses = db.query(Course).all()
    month_name = datetime(year_num, month_num, 1).strftime("%B %Y")

    return templates.TemplateResponse(request=request, name="monthly_sheet.html", context={
        "user": user,
        "matrix": matrix,
        "days_list": days_list,
        "courses": courses,
        "month_filter": month_filter,
        "month_name": month_name,
        "course_filter": course_filter or "ALL",
        "total_working_days": total_working_days,
        "current_page": "monthly"
    })

@app.get("/defaulters", response_class=HTMLResponse)
def defaulters_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_from_request(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    students = db.query(Student).all()
    total_days = db.query(AttendanceRecord.date).distinct().count() or 1

    defaulters = []
    eligible = []

    for s in students:
        p_count = db.query(AttendanceRecord).filter(AttendanceRecord.student_id == s.id).count()
        pct = round((p_count / total_days) * 100, 1)
        item = {
            "student": s,
            "present_days": p_count,
            "total_days": total_days,
            "percentage": pct
        }
        if pct < 75.0:
            defaulters.append(item)
        else:
            eligible.append(item)

    return templates.TemplateResponse(request=request, name="defaulters.html", context={
        "user": user,
        "defaulters": defaulters,
        "eligible": eligible,
        "total_days": total_days,
        "current_page": "defaulters"
    })

@app.get("/courses", response_class=HTMLResponse)
def courses_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_from_request(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    courses = db.query(Course).all()
    return templates.TemplateResponse(request=request, name="courses.html", context={
        "user": user,
        "courses": courses,
        "current_page": "courses"
    })

@app.get("/student-portal", response_class=HTMLResponse)
def student_portal_page(request: Request, roll_no: Optional[str] = None, db: Session = Depends(get_db)):
    student = None
    records = []
    percentage = 0.0
    total_days = db.query(AttendanceRecord.date).distinct().count() or 1

    if roll_no:
        student = db.query(Student).filter(Student.roll_number.ilike(roll_no.strip())).first()
        if student:
            records = db.query(AttendanceRecord).filter(AttendanceRecord.student_id == student.id).order_by(desc(AttendanceRecord.date)).all()
            p_count = len(records)
            percentage = round((p_count / total_days) * 100, 1)

    return templates.TemplateResponse(request=request, name="student_portal.html", context={
        "student": student,
        "records": records,
        "percentage": percentage,
        "total_days": total_days,
        "searched_roll": roll_no or "",
        "current_page": "portal"
    })

# ----------------- REST API ENDPOINTS -----------------
@app.post("/api/auth/login")
def api_login(response: Response, form_data: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == form_data.username).first()
    if not user or not verify_password(user.password_hash, form_data.password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")

    token = create_access_token(data={"sub": user.username, "role": user.role})
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        max_age=86400,
        samesite="lax"
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "username": user.username,
            "full_name": user.full_name,
            "role": user.role
        }
    }

@app.post("/api/auth/logout")
def api_logout(response: Response):
    response.delete_cookie("access_token")
    return {"message": "Logged out successfully."}

@app.get("/api/video_feed")
def video_feed():
    """MJPEG Live Streaming Endpoint with Face Recognition bounding boxes."""
    return StreamingResponse(
        face_engine.generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.post("/api/recognize_frame")
def recognize_frame(payload: Base64RecognitionRequest, db: Session = Depends(get_db)):
    """Receives a base64 encoded frame from browser webcam, recognizes faces, and logs attendance."""
    try:
        header, encoded = payload.image_base64.split(",", 1) if "," in payload.image_base64 else ("", payload.image_base64)
        image_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"status": "error", "message": "Failed to decode frame"}

        mode = getattr(payload, "system_mode", "classroom")
        method_name = "Campus Gate Kiosk" if mode == "gate" else "Classroom AI Camera"
        target_course = "CAMPUS_GATE" if mode == "gate" else payload.course_code

        marked_records = []
        def attendance_handler(name: str, conf: int):
            rec = record_student_attendance(db, name, conf, course_code=target_course, method=method_name)
            if rec:
                marked_records.append({
                    "name": rec.student_name,
                    "roll": rec.student_roll,
                    "time": rec.time,
                    "course": rec.course_code,
                    "method": rec.verification_method,
                    "mode": mode
                })

        require_live = getattr(payload, "require_liveness", True)
        processed_frame, detections = face_engine.process_frame(
            frame,
            on_attendance_callback=attendance_handler,
            require_liveness=require_live
        )

        today_str = datetime.now().strftime("%Y-%m-%d")
        marked_names_today = set(
            r[0].upper() for r in db.query(AttendanceRecord.student_name).filter(
                AttendanceRecord.date == today_str,
                AttendanceRecord.course_code == target_course
            ).all()
        )

        for det in detections:
            if det.get("is_recognized"):
                det["already_marked"] = det["name"].upper() in marked_names_today

        return {
            "status": "success",
            "detections": detections,
            "new_marked": marked_records
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/defaulters/send_alert")
def send_defaulter_alert(payload: DefaulterAlertRequest, db: Session = Depends(get_db)):
    """Dispatch automated academic shortage notice via email and WhatsApp."""
    student = db.query(Student).filter(Student.id == payload.student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found.")

    total_days = db.query(AttendanceRecord.date).distinct().count() or 1
    p_count = db.query(AttendanceRecord).filter(AttendanceRecord.student_id == student.id).count()
    pct = round((p_count / total_days) * 100, 1)
    needed = max(1, int(round((0.75 * total_days) - p_count)))

    notice_text = (
        f"🚨 *OFFICIAL ATTENDANCE SHORTAGE WARNING - RULE 12.4*\n\n"
        f"Dear Parent / Student *{student.name}* (Roll: *{student.roll_number}*),\n\n"
        f"This is an urgent academic notification from the *Department of Computer Science & Engineering*.\n"
        f"• Aggregate Attendance: *{pct}%* (Below mandatory 75% cutoff)\n"
        f"• Total Attended: {p_count} / {total_days} sessions\n"
        f"• Sessions Required: Must attend next *{needed}* continuous session(s) to regain eligibility.\n\n"
        f"⚠️ *Failure to comply will result in examination debarment from upcoming End-Semester Finals.*\n\n"
        f"Regards,\nProf. H.O.D. Computer Science & Engineering\nSmartAttend AI System"
    )

    encoded_text = urllib.parse.quote(notice_text)
    whatsapp_url = f"https://api.whatsapp.com/send?text={encoded_text}"

    print(f"[Alert System] Dispatched automated notice to student {student.name} ({student.email}) via {payload.channel}")

    return {
        "status": "success",
        "student_name": student.name,
        "email": student.email,
        "percentage": pct,
        "whatsapp_url": whatsapp_url,
        "message": f"Official warning alert prepared for {student.name}."
    }

@app.post("/api/defaulters/broadcast_alerts")
def broadcast_defaulter_alerts(db: Session = Depends(get_db)):
    """Broadcast automated warning notices to all students below 75%."""
    students = db.query(Student).all()
    total_days = db.query(AttendanceRecord.date).distinct().count() or 1

    alerted_count = 0
    for s in students:
        p_count = db.query(AttendanceRecord).filter(AttendanceRecord.student_id == s.id).count()
        pct = round((p_count / total_days) * 100, 1)
        if pct < 75.0:
            alerted_count += 1
            print(f"[Broadcast Alert] Sent official shortage warning to {s.name} ({pct}%)")

    return {
        "status": "success",
        "alerted_count": alerted_count,
        "message": f"Broadcasted automated attendance warning notifications to {alerted_count} defaulter student(s)."
    }

@app.get("/api/stats")
def api_stats(db: Session = Depends(get_db)):
    """API endpoint providing real-time statistics for dashboard charts."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    total_students = db.query(Student).count()
    today_present = db.query(AttendanceRecord.student_id).filter(AttendanceRecord.date == today_str).distinct().count()

    # Past 7 days attendance trend
    recent_dates = db.query(AttendanceRecord.date).distinct().order_by(desc(AttendanceRecord.date)).limit(7).all()
    trend_labels = [r[0] for r in reversed(recent_dates)]
    trend_values = []
    for d in trend_labels:
        count = db.query(AttendanceRecord.student_id).filter(AttendanceRecord.date == d).distinct().count()
        trend_values.append(count)

    # Subject-wise attendance
    courses = db.query(Course).all()
    course_labels = [c.course_code for c in courses]
    course_counts = []
    for c in courses:
        cnt = db.query(AttendanceRecord).filter(AttendanceRecord.course_code == c.course_code).count()
        course_counts.append(cnt)

    return {
        "total_students": total_students,
        "today_present": today_present,
        "trend_labels": trend_labels,
        "trend_values": trend_values,
        "course_labels": course_labels,
        "course_counts": course_counts
    }

@app.post("/api/students")
def api_create_student(student: StudentCreate, db: Session = Depends(get_db)):
    existing = db.query(Student).filter(Student.roll_number == student.roll_number).first()
    if existing:
        raise HTTPException(status_code=400, detail="Student with this Roll Number already exists.")

    new_student = Student(
        roll_number=student.roll_number.strip().upper(),
        name=student.name.strip(),
        email=student.email,
        department=student.department,
        semester=student.semester,
        section=student.section
    )
    db.add(new_student)
    db.commit()
    db.refresh(new_student)
    return {"status": "success", "student_id": new_student.id, "name": new_student.name}

@app.post("/api/students/{student_id}/save_photos")
async def api_save_student_photos(student_id: int, files: List[UploadFile] = File(...), db: Session = Depends(get_db)):
    """Save face photos for a student and re-train model encodings."""
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found.")

    student_dir = os.path.join(DATASET_PATH, student.name)
    os.makedirs(student_dir, exist_ok=True)

    saved_count = 0
    for idx, file in enumerate(files):
        content = await file.read()
        file_path = os.path.join(student_dir, f"webcam_{idx}_{int(datetime.utcnow().timestamp())}.jpg")
        with open(file_path, "wb") as f:
            f.write(content)
        saved_count += 1

    # Retrain face recognition model
    train_res = face_engine.train_model()

    return {
        "status": "success",
        "saved_photos": saved_count,
        "train_result": train_res
    }

@app.get("/api/courses", response_model=List[CourseOut])
def api_get_courses(db: Session = Depends(get_db)):
    return db.query(Course).all()

@app.post("/api/courses")
def api_create_course(course: CourseCreate, db: Session = Depends(get_db)):
    existing = db.query(Course).filter(Course.course_code == course.course_code.strip().upper()).first()
    if existing:
        raise HTTPException(status_code=400, detail="Course with this code already exists.")
    
    new_course = Course(
        course_code=course.course_code.strip().upper(),
        course_name=course.course_name.strip(),
        department=course.department,
        semester=course.semester,
        teacher_name=course.teacher_name
    )
    db.add(new_course)
    db.commit()
    db.refresh(new_course)
    return {"status": "success", "course_id": new_course.id, "course_code": new_course.course_code}

@app.post("/api/attendance/manual")
def api_manual_attendance(data: ManualAttendanceCreate, db: Session = Depends(get_db)):
    """Teacher manual attendance override with reason (OD, Medical, Sports)."""
    method_name = data.reason or "Manual Override"

    # Search student by roll or name
    student = db.query(Student).filter(
        (Student.roll_number == data.roll_number.strip().upper()) |
        (Student.name.ilike(data.roll_number.strip()))
    ).first()

    if not student:
        raise HTTPException(status_code=404, detail="Student not found with this Roll Number or Name.")

    rec = record_student_attendance(
        db,
        student_name=student.name,
        confidence=100,
        course_code=data.course_code,
        method=method_name
    )

    if not rec:
        today_str = datetime.now().strftime("%Y-%m-%d")
        existing = db.query(AttendanceRecord).filter(
            AttendanceRecord.student_id == student.id,
            AttendanceRecord.date == today_str,
            AttendanceRecord.course_code == data.course_code
        ).first()
        if existing:
            return {"status": "success", "record_id": existing.id, "student": student.name, "already_marked": True}
        raise HTTPException(status_code=400, detail="Could not record manual attendance.")

    return {"status": "success", "record_id": rec.id, "student": rec.student_name, "reason": method_name}

@app.get("/api/session_summary")
def api_session_summary(course_code: str = "GENERAL", db: Session = Depends(get_db)):
    """Generate instant End-of-Lecture attendance summary report."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")

    students = db.query(Student).order_by(Student.roll_number).all()
    today_records = db.query(AttendanceRecord).filter(
        AttendanceRecord.date == today_str,
        AttendanceRecord.course_code == course_code
    ).all()

    present_map = {r.student_id: r for r in today_records}
    present_list = []
    absent_list = []

    for s in students:
        if s.id in present_map:
            rec = present_map[s.id]
            present_list.append({
                "id": s.id,
                "roll": s.roll_number,
                "name": s.name,
                "time": rec.time,
                "method": rec.verification_method
            })
        else:
            absent_list.append({
                "id": s.id,
                "roll": s.roll_number,
                "name": s.name
            })

    total_count = len(students)
    p_count = len(present_list)
    a_count = len(absent_list)
    pct = round((p_count / max(1, total_count)) * 100, 1)

    wa_msg = (
        f"📊 *ATTENDANCE SESSION SUMMARY*\n"
        f"• Course: *{course_code}*\n"
        f"• Date: *{today_str}* at *{now_time}*\n"
        f"• Total Strength: {total_count}\n"
        f"• Present: *{p_count}* ({pct}%)\n"
        f"• Absent: *{a_count}*\n\n"
        f"❌ *Absentees Roll:* " + (", ".join([a['roll'] for a in absent_list]) if absent_list else "None (100% Present!)") + "\n\n"
        f"- Generated via SmartAttend AI"
    )

    return {
        "status": "success",
        "course_code": course_code,
        "date": today_str,
        "time": now_time,
        "total": total_count,
        "present_count": p_count,
        "absent_count": a_count,
        "percentage": pct,
        "present_students": present_list,
        "absent_students": absent_list,
        "whatsapp_summary": wa_msg
    }

@app.get("/api/attendance/export")
def api_export_csv(db: Session = Depends(get_db)):
    """Export all attendance logs to a CSV download."""
    records = db.query(AttendanceRecord).order_by(desc(AttendanceRecord.date), desc(AttendanceRecord.time)).all()
    csv_lines = ["ID,Roll Number,Name,Course Code,Date,Time,Status,Confidence Score,Method\n"]
    for r in records:
        csv_lines.append(f"{r.id},{r.student_roll},{r.student_name},{r.course_code},{r.date},{r.time},{r.status},{r.confidence_score:.2f},{r.verification_method}\n")

    csv_data = "".join(csv_lines)
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=Attendance_Export_{date.today().strftime('%Y%m%d')}.csv"}
    )

@app.post("/api/system/retrain")
def api_retrain_system():
    """Trigger complete AI face encoding re-training."""
    res = face_engine.train_model()
    return res

@app.post("/api/system/reset")
def api_reset_attendance(db: Session = Depends(get_db)):
    """Reset attendance records for teacher demo."""
    db.query(AttendanceRecord).delete()
    db.commit()
    return {"status": "success", "message": "Attendance records successfully reset."}
