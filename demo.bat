@echo off
title Smart Attendance System - Demo Control Panel
cd /d "%~dp0"

:MENU
cls
echo =======================================================
echo     📸 SMART ATTENDANCE SYSTEM - 4TH YEAR MAJOR PROJECT
echo =======================================================
echo.
echo   [1] Launch Full Enterprise Website (FastAPI Web App)  *** RECOMMENDED ***
echo   [2] Reset System (Purana Model, Dataset aur Attendance Khatam)
echo   [3] Capture New Face via CLI (Terminal Script)
echo   [4] Train Model via CLI (Terminal Script)
echo   [5] Start Attendance via CLI (OpenCV Window)
echo   [6] View Attendance Records (Attendance.csv)
echo   [7] Exit
echo.
echo =======================================================
set /p choice="Enter your choice (1-7): "

if "%choice%"=="1" goto WEBSITE
if "%choice%"=="2" goto RESET
if "%choice%"=="3" goto CAPTURE
if "%choice%"=="4" goto TRAIN
if "%choice%"=="5" goto RECOGNIZE
if "%choice%"=="6" goto VIEW
if "%choice%"=="7" goto EXIT

echo Invalid Choice! Please enter 1-7.
timeout /t 2 >nul
goto MENU

:WEBSITE
cls
echo Starting Web Server... Open http://localhost:8000
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe run_server.py
) else (
    python run_server.py
)
echo.
pause
goto MENU

:RESET
cls
echo Resetting system...
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe reset_system.py
) else (
    python reset_system.py
)
echo.
pause
goto MENU

:CAPTURE
cls
echo Starting Face Capture...
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe capture_faces.py
) else (
    python capture_faces.py
)
echo.
pause
goto MENU

:TRAIN
cls
echo Training Face Recognition Model...
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe train_faces.py
) else (
    python train_faces.py
)
echo.
pause
goto MENU

:RECOGNIZE
cls
echo Starting Attendance Recognition System...
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe recognize_attendance.py
) else (
    python recognize_attendance.py
)
echo.
pause
goto MENU

:VIEW
cls
echo Current Attendance Records:
echo -------------------------------------------------------
if exist "Attendance.csv" (
    type Attendance.csv
) else (
    echo Attendance.csv not found yet.
)
echo.
echo -------------------------------------------------------
pause
goto MENU

:EXIT
exit
