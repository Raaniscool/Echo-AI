@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python environment...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo Could not create the environment. Install Python 3.10 or newer and try again.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo Installing ECHO-AI and dashboard requirements...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -e ".[dashboard,test]"
    if errorlevel 1 (
        echo Installation failed. Check your internet connection and Python installation.
        pause
        exit /b 1
    )
)

echo Starting ECHO-AI Workbench...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
