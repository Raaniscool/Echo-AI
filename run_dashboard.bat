@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0ECHO-AI.exe" (
    start "" "%~dp0ECHO-AI.exe"
) else if exist "%~dp0dist\ECHO-AI.exe" (
    start "" "%~dp0dist\ECHO-AI.exe"
) else (
    echo ECHO-AI.exe was not found.
    echo Download and extract the ECHO-AI-Windows build from the GitHub Actions page.
    pause
)
