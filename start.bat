@echo off
rem Starts the local dashboard at http://127.0.0.1:8642/ - press Ctrl+C here to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run install.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m snowlab dashboard %*
if errorlevel 1 pause
