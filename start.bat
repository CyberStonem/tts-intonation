@echo off
chcp 65001 > nul
title TTS Intonation

echo ============================================
echo   TTS Intonation
echo ============================================
echo.

if not exist venv310\Scripts\python.exe (
    echo Creating Python 3.10 virtual environment...
    py -3.10 -m venv venv310
    if errorlevel 1 (
        echo [ERROR] Could not create venv. Install Python 3.10 first.
        pause
        exit /b 1
    )
)

echo Installing dependencies...
venv310\Scripts\python.exe -m pip install --upgrade pip
venv310\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo.
echo Starting Gradio app...
echo The local URL will be printed below.
echo Press Ctrl+C to stop.
echo.

venv310\Scripts\python.exe app.py

pause
