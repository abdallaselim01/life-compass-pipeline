@echo off
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
set "PY=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -B -u -m lifecompass.listener
pause
