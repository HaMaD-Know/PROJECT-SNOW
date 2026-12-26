@echo off
rem Installs PROJECT SNOW into this folder. Options: install.bat -Gpu  -SkipTests
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set code=%errorlevel%
pause
exit /b %code%
