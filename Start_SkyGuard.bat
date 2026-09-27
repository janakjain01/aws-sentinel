@echo off
setlocal
cd /d "%~dp0"
title SkyGuard AI - Starting System...

echo ====================================================================
echo                 SkyGuard AI: AWS Sentinel System
echo ====================================================================
echo.
echo [1/2] Checking Python environment...

set PYTHON_CMD=python
if exist ".\.venv\Scripts\python.exe" (
    set PYTHON_CMD=.\.venv\Scripts\python.exe
)

echo [2/2] Starting server and opening dashboard in your browser...

:: Check if server is already running on port 8000
netstat -ano | findstr :8000 >nul 2>&1
if errorlevel 1 (
    start "" /b %PYTHON_CMD% src\serve.py --port 8000
    timeout /t 2 /nobreak >nul
) else (
    echo [*] Server is already running on port 8000.
)

:: Launch browser directly to dashboard
start http://127.0.0.1:8000

echo.
echo ====================================================================
echo  SkyGuard AI Dashboard is OPEN in your browser!
echo  URL: http://127.0.0.1:8000
echo.
echo  Quick Links:
echo    - Main Sentinel Dashboard:    http://127.0.0.1:8000
echo    - Interactive GIS Map:        http://127.0.0.1:8000/map
echo    - Fault Simulator Sandbox:    http://127.0.0.1:8000/simulator
echo    - Historical Trend Analytics: http://127.0.0.1:8000/trends
echo ====================================================================
echo.
echo  [NOTE] Keep this window open while using the dashboard.
echo         Close this window when finished.
echo.

%PYTHON_CMD% -c "import time; [time.sleep(1) for _ in iter(int, 1)]"
