import os
import hashlib
import hmac
import base64
import json
import binascii
from datetime import datetime, timedelta
from typing import Optional
from fastapi import Request, HTTPException, status, Depends
from sqlalchemy.orm import Session
from .database import get_db
from .models import User

try:
    import jwt
except ImportError:
    jwt = None

SECRET_KEY = "smart-attendance-major-project-super-secret-key-2026"
ACCESS_TOKEN_EXPIRE_HOURS = 24

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode('ascii')

def _b64url_decode(s: str) -> bytes:
    padding = '=' * (-len(s) % 4)
    return base64.urlsafe_b64decode((s + padding).encode('ascii'))

def hash_password(password: str) -> str:
    """Hash a password with PBKDF2 HMAC SHA-256 and a random salt."""
    salt = os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    salt_hex = binascii.hexlify(salt).decode("ascii")
    key_hex = binascii.hexlify(key).decode("ascii")
    return f"{salt_hex}:{key_hex}"

def verify_password(stored_password_hash: str, provided_password: str) -> bool:
    """Verify stored salt:key against provided password."""
    try:
        salt_hex, key_hex = stored_password_hash.split(":")
        salt = binascii.unhexlify(salt_hex.encode("ascii"))
        expected_key = binascii.unhexlify(key_hex.encode("ascii"))
        new_key = hashlib.pbkdf2_hmac("sha256", provided_password.encode("utf-8"), salt, 100_000)
        return new_key == expected_key
    except Exception:
        return False

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Generate a JWT token with expiry (using PyJWT or native standard library)."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    to_encode["exp"] = int(expire.timestamp())

    if jwt:
        return jwt.encode(to_encode, SECRET_KEY, algorithm="HS256")

    # Native Python standard library JWT generation (RFC 7519)
    header = {"alg": "HS256", "typ": "JWT"}
    header_b64 = _b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))
    payload_b64 = _b64url_encode(json.dumps(to_encode, separators=(',', ':')).encode('utf-8'))
    signing_input = f"{header_b64}.{payload_b64}".encode('ascii')
    sig = hmac.new(SECRET_KEY.encode('utf-8'), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{header_b64}.{payload_b64}.{sig_b64}"

def decode_access_token(token: str) -> Optional[dict]:
    """Decode and validate a JWT token (using PyJWT or native standard library)."""
    try:
        if jwt:
            return jwt.decode(token, SECRET_KEY, algorithms=["HS256"])

        # Native Python standard library JWT verification
        parts = token.split('.')
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode('ascii')
        expected_sig = hmac.new(SECRET_KEY.encode('utf-8'), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode('utf-8'))
        exp = payload.get("exp")
        if exp and datetime.utcnow().timestamp() > exp:
            return None
        return payload
    except Exception:
        return None

def get_current_user_from_request(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    """Retrieve current logged in user from either Cookie or Authorization header."""
    token = None
    # 1. Check Authorization header
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header.split(" ")[1]
    
    # 2. Check Cookie
    if not token:
        token = request.cookies.get("access_token")

    if not token:
        return None

    payload = decode_access_token(token)
    if not payload:
        return None

    username = payload.get("sub")
    if not username:
        return None

    user = db.query(User).filter(User.username == username).first()
    return user

def require_auth(request: Request, db: Session = Depends(get_db)) -> User:
    """Raise 401 if user is not authenticated."""
    user = get_current_user_from_request(request, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or not authenticated. Please login."
        )
    return user
