@echo off
rem StretchLab launcher for Windows.
rem Uses its own virtual environment .venv-windows next to this file (never shared with
rem macOS: see run_stretchlab.sh). Creates it and installs requirements on first run, and
rem re-installs when requirements.txt changes.
rem Override the location with:  set STRETCHLAB_VENV=D:\somewhere\venv
setlocal
cd /d "%~dp0"
if "%STRETCHLAB_VENV%"=="" set "STRETCHLAB_VENV=%~dp0.venv-windows"
set "PY=%STRETCHLAB_VENV%\Scripts\python.exe"

if not exist "%PY%" (
  echo [StretchLab] Creating Windows virtual environment in "%STRETCHLAB_VENV%" ...
  where py >nul 2>nul && (py -3 -m venv "%STRETCHLAB_VENV%") || (python -m venv "%STRETCHLAB_VENV%")
  if errorlevel 1 (
    echo [StretchLab] Could not create the virtual environment. Install Python 3.10+ first.
    pause
    exit /b 1
  )
)

fc /b "%~dp0requirements.txt" "%STRETCHLAB_VENV%\requirements.installed" >nul 2>nul
if errorlevel 1 (
  echo [StretchLab] Installing requirements ...
  "%PY%" -m pip install --upgrade pip
  "%PY%" -m pip install -r "%~dp0requirements.txt"
  if errorlevel 1 (
    echo [StretchLab] Installing requirements failed.
    pause
    exit /b 1
  )
  copy /y "%~dp0requirements.txt" "%STRETCHLAB_VENV%\requirements.installed" >nul
)

rem numba's compiled-kernel cache is per machine, so keep it inside the venv
set "NUMBA_CACHE_DIR=%STRETCHLAB_VENV%\numba_cache"
"%PY%" -m stretchlab %*
