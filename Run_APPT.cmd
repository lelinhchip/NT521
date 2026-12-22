@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=F:\APPT\.venv-nt521-demo\Scripts\python.exe"
if defined APPT_DEMO_PYTHON set "PY=%APPT_DEMO_PYTHON%"
if not exist "%PY%" (
 echo Python for APPT is missing. See demo_streamlit\README.md.
 pause
 exit /b 1
)
"%PY%" demo_streamlit\launch.py
if errorlevel 1 pause
