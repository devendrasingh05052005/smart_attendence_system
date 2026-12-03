@echo off
title SmartAttend AI - Enterprise Major Project Web Server
cd /d "%~dp0"
echo Starting SmartAttend AI Web Application...
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe run_server.py
) else (
    python run_server.py
)
pause
