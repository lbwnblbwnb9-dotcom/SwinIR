@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python Launcher was not found. Install Python 3.10 x64 first.
    pause
    exit /b 1
)

py -3.10 --version >nul 2>nul
if errorlevel 1 (
    echo Python 3.10 was not found. Install Python 3.10 x64 first.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    py -3.10 -m venv .venv
    if errorlevel 1 goto :error
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error

".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto :error

".venv\Scripts\python.exe" -m pip install -r requirements-web.txt
if errorlevel 1 goto :error

echo.
echo Setup complete. Double-click start_windows.bat to launch the app.
pause
exit /b 0

:error
echo.
echo Setup failed. Check the error above and try again.
pause
exit /b 1
