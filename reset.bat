@echo off
title Reset Smart Attendance System
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe reset_system.py
) else (
    python reset_system.py
)
pause
