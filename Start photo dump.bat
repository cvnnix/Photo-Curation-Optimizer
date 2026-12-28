@echo off
title Photo dump
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Setting up. This happens once and takes a few minutes.
    py -m venv .venv
    if errorlevel 1 (
        echo.
        echo Python was not found. Install it from https://www.python.org/downloads/ and try again.
        pause
        exit /b 1
    )
)
fc /b requirements.txt .venv\installed.txt >nul 2>&1
if errorlevel 1 (
    .venv\Scripts\python -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 (
        echo.
        echo The setup did not finish. Check your internet connection and try again.
        pause
        exit /b 1
    )
    copy /y requirements.txt .venv\installed.txt >nul
)
if "%~1"=="" (
    .venv\Scripts\python -m photodump start
) else (
    .venv\Scripts\python -m photodump %*
)
pause
