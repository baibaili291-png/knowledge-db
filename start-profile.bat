@echo off
cd /d "%~dp0"
echo 1. VMware services (192.168.56.100)
echo 2. Local services (settings from .env)
choice /c 12 /n /m "Choose [1/2]: "
if errorlevel 2 (
    ".venv\Scripts\python.exe" run_profile.py local
) else (
    ".venv\Scripts\python.exe" run_profile.py vm
)
echo.
pause
