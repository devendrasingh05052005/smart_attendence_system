from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from .database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(100), nullable=False)
    role = Column(String(20), default="Faculty")  # Admin, Faculty
    created_at = Column(DateTime, default=datetime.utcnow)

class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True, index=True)
    roll_number = Column(String(50), unique=True, index=True, nullable=False)
    name = Column(String(100), nullable=False)
    email = Column(String(100), nullable=True)
    department = Column(String(100), default="Computer Science & Engineering")
    semester = Column(Integer, default=8)
    section = Column(String(10), default="A")
    photo_path = Column(String(255), nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    attendances = relationship("AttendanceRecord", back_populates="student", cascade="all, delete-orphan")

class Course(Base):
    __tablename__ = "courses"

    id = Column(Integer, primary_key=True, index=True)
    course_code = Column(String(20), unique=True, index=True, nullable=False)
    course_name = Column(String(150), nullable=False)
    department = Column(String(100), default="Computer Science & Engineering")
    semester = Column(Integer, default=8)
    teacher_name = Column(String(100), default="Prof. Admin")
    created_at = Column(DateTime, default=datetime.utcnow)

    attendances = relationship("AttendanceRecord", back_populates="course")

class AttendanceRecord(Base):
    __tablename__ = "attendance_records"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, ForeignKey("students.id"), nullable=False)
    student_roll = Column(String(50), index=True, nullable=False)
    student_name = Column(String(100), nullable=False)
    course_id = Column(Integer, ForeignKey("courses.id"), nullable=True)
    course_code = Column(String(20), default="GENERAL")
    date = Column(String(20), index=True, nullable=False)  # YYYY-MM-DD
    time = Column(String(20), nullable=False)              # HH:MM:SS
    status = Column(String(20), default="Present")         # Present, Late
    confidence_score = Column(Float, default=1.0)          # 0.0 - 1.0
    verification_method = Column(String(30), default="Face Recognition") # Face Recognition, Manual Override
    created_at = Column(DateTime, default=datetime.utcnow)

    student = relationship("Student", back_populates="attendances")
    course = relationship("Course", back_populates="attendances")

class SystemSetting(Base):
    __tablename__ = "system_settings"

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String(50), unique=True, index=True, nullable=False)
    value = Column(String(255), nullable=False)
    description = Column(String(255), nullable=True)
