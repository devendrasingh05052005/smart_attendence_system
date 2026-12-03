from pydantic import BaseModel, EmailStr
from typing import Optional, List
from datetime import datetime

class LoginRequest(BaseModel):
    username: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict

class StudentCreate(BaseModel):
    roll_number: str
    name: str
    email: Optional[str] = None
    department: str = "Computer Science & Engineering"
    semester: int = 8
    section: str = "A"

class StudentOut(BaseModel):
    id: int
    roll_number: str
    name: str
    email: Optional[str]
    department: str
    semester: int
    section: str
    is_active: bool
    photo_path: Optional[str]
    created_at: datetime
    attendance_count: Optional[int] = 0
    attendance_percentage: Optional[float] = 0.0

    class Config:
        from_attributes = True

class CourseCreate(BaseModel):
    course_code: str
    course_name: str
    department: str = "Computer Science & Engineering"
    semester: int = 8
    teacher_name: str = "Faculty"

class CourseOut(BaseModel):
    id: int
    course_code: str
    course_name: str
    department: str
    semester: int
    teacher_name: str

    class Config:
        from_attributes = True

class AttendanceOut(BaseModel):
    id: int
    student_roll: str
    student_name: str
    course_code: str
    date: str
    time: str
    status: str
    confidence_score: float
    verification_method: str

    class Config:
        from_attributes = True

class ManualAttendanceCreate(BaseModel):
    roll_number: str
    course_code: str = "GENERAL"
    date: Optional[str] = None
    status: str = "Present"
    reason: Optional[str] = "Manual Override"

class Base64RecognitionRequest(BaseModel):
    image_base64: str
    course_code: str = "GENERAL"
    system_mode: str = "classroom"  # "classroom" or "gate"
    require_liveness: Optional[bool] = True

class DefaulterAlertRequest(BaseModel):
    student_id: int
    channel: str = "both"
