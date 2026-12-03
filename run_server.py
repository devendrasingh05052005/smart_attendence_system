import os
import sys
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
venv_python = os.path.join(BASE_DIR, "venv", "Scripts", "python.exe")

# Auto-switch to virtual environment python if available and not already in it
if os.path.exists(venv_python) and os.path.normcase(sys.executable) != os.path.normcase(venv_python):
    print("⚡ Auto-switching to project virtual environment (venv)...")
    result = subprocess.call([venv_python] + sys.argv, cwd=BASE_DIR)
    sys.exit(result)

# Ensure project root is in sys.path and cwd
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

import webbrowser
import threading
import time
import uvicorn

def open_browser():
    time.sleep(1.5)
    url = "http://localhost:8000"
    print(f"\n🌐 Opening web application in your browser: {url}")
    try:
        webbrowser.open(url)
    except Exception:
        pass

if __name__ == "__main__":
    print("\n" + "="*65)
    print("  🚀 SMARTATTEND AI - BIOMETRIC ATTENDANCE ENTERPRISE SYSTEM")
    print("  🎓 B.Tech Final Year (4th Year) Major Project")
    print("="*65)
    print("  🌐 Web Dashboard:       http://localhost:8000")
    print("  📚 Swagger API Docs:    http://localhost:8000/docs")
    print("  🎓 Student Self-Portal: http://localhost:8000/student-portal")
    print("  🔑 Admin Login:         admin / admin123")
    print("="*65 + "\n")

    threading.Thread(target=open_browser, daemon=True).start()

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=False)
