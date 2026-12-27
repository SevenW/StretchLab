@echo off
rem Launch StretchLab with the local virtual environment (see README "Quick start").
set VENV=%USERPROFILE%\.venvs\stretchlab
if not exist "%VENV%\Scripts\python.exe" (
  echo Virtual environment not found at %VENV%
  echo Create it:  python -m venv "%VENV%" ^&^& "%VENV%\Scripts\python" -m pip install -r "%~dp0requirements.txt"
  pause
  exit /b 1
)
cd /d "%~dp0"
"%VENV%\Scripts\python.exe" -m stretchlab %*
