@echo off
setlocal EnableExtensions EnableDelayedExpansion
REM -- AI Deepfake Interaction System - Startup Script --
REM Run this from the project root: start_server.bat

cd /d "%~dp0"

REM Force UTF-8 throughout Python so Unicode characters in model output
REM (arrows, checkmarks etc.) don't crash on Windows cp1252 console encoding.
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set PYTHONPATH=%~dp0

REM NOTE: HF_HUB_OFFLINE used to be forced on unconditionally which blocked
REM the one-time F5-TTS checkpoint download on a fresh machine. Leave the
REM variable alone unless the operator sets it themselves.
REM set HF_HUB_OFFLINE=1

REM Force pyarrow onto the system allocator. With its default bundled memory
REM pool, importing pyarrow (reached via datasets -> pandas) crashes the
REM process with an access violation (0xC0000005) once torch/librosa are
REM already resident. Using the system pool makes the backend import reliably.
set ARROW_DEFAULT_MEMORY_POOL=system

REM Kill any stale server already on port 8000 (prevents "address in use" crash)
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }" >nul 2>&1

echo =============================================================
echo  AI-Based Deepfake Interaction System  ^|  CENG 384
echo =============================================================
echo.

set "PYEXE=%~dp0venv311\Scripts\python.exe"
set "NEEDS_SETUP=0"
if not exist "%PYEXE%" (
    echo [SETUP] venv311 not found.
    set "NEEDS_SETUP=1"
)

if "!NEEDS_SETUP!"=="1" (
    REM --- Find a Python 3.11 executable (kept separate from its args) ---
    set "PYEXEC="
    set "PYVER="
    set "HAVE_PY=0"

    py -3.11 --version >nul 2>&1
    if not errorlevel 1 (
        set "PYEXEC=py"
        set "PYVER=-3.11"
        set "HAVE_PY=1"
    )

    if "!HAVE_PY!"=="0" (
        python3.11 --version >nul 2>&1
        if not errorlevel 1 (
            set "PYEXEC=python3.11"
            set "PYVER="
            set "HAVE_PY=1"
        )
    )

    if "!HAVE_PY!"=="0" (
        python --version >nul 2>&1
        if not errorlevel 1 (
            set "PYEXEC=python"
            set "PYVER="
            set "HAVE_PY=1"
        )
    )

    if "!HAVE_PY!"=="0" (
        if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
            set "PYEXEC=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
            set "PYVER="
            set "HAVE_PY=1"
        )
    )

    if "!HAVE_PY!"=="0" (
        echo.
        echo [ERROR] Python 3.11 was not found on this machine.
        echo [ERROR] Install it from https://www.python.org/downloads/release/python-3119/
        echo [ERROR] During install, CHECK "Add Python to PATH".
        echo [ERROR] Then run this file again.
        echo.
        pause
        exit /b 1
    )

    echo [SETUP] Using Python: !PYEXEC! !PYVER!
    "!PYEXEC!" !PYVER! -m venv venv311
    if errorlevel 1 (
        echo [ERROR] Failed to setup venv311. Make sure Python 3.11 is installed.
        pause
        exit /b 1
    )

    echo [SETUP] Installing PyTorch 2.5.1 ^(CUDA 12.1 wheels are not on PyPI^)...
    "%PYEXE%" -m pip install --upgrade pip
    "%PYEXE%" -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    if errorlevel 1 (
        echo [WARN] CUDA torch install failed - retrying with CPU-only wheels...
        "%PYEXE%" -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
        if errorlevel 1 (
            echo [ERROR] PyTorch installation failed.
            pause
            exit /b 1
        )
    )

    echo [SETUP] Installing remaining dependencies from requirements.txt...
    "%PYEXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Dependency installation failed.
        echo [ERROR] The partially-built venv311 has been removed so the next
        echo [ERROR] run starts clean. Fix the error above, then run this file again.
        echo.
        pause
        cd /d "%~dp0"
        rmdir /s /q "venv311" >nul 2>&1
        endlocal
        exit /b 1
    )

    echo [SETUP] Environment setup complete.
    echo.
)

"%PYEXE%" --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] venv311 appears broken.
    echo [ERROR] Delete the venv311 folder and run this file again.
    pause
    exit /b 1
)

REM 1. Generate placeholder templates if they don't exist
if not exist "backend\dsp_models\templates\profile_1.jpg" (
    echo [SETUP] Generating placeholder face templates...
    "%PYEXE%" generate_templates.py
    echo.
)

REM 2. Download missing ML models (the downloader skips files already present)
set "NEED_MODELS=0"
if not exist "backend\dsp_models\inswapper_128.onnx" set "NEED_MODELS=1"
if not exist "backend\dsp_models\simswap_256.onnx" set "NEED_MODELS=1"
if not exist "backend\dsp_models\crossface_simswap.onnx" set "NEED_MODELS=1"
if not exist "backend\dsp_models\codeformer.onnx" set "NEED_MODELS=1"
if not exist "backend\dsp_models\blendswap_256.onnx" set "NEED_MODELS=1"
if "!NEED_MODELS!"=="1" (
    echo [SETUP] Downloading missing ML models ^(inswapper, simswap, crossface, codeformer, blendswap^)...
    "%PYEXE%" download_models.py
    echo.
)

REM 3. Start FastAPI backend
echo [SERVER] Starting backend on http://127.0.0.1:8000
echo [SERVER] First launch downloads the F5-TTS model (~1.3 GB) - be patient :).
echo [SERVER] Set HF_HUB_OFFLINE=1 before running this file to force offline mode.
echo [SERVER] Press Ctrl+C to stop.
echo.
"%PYEXE%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

echo.
echo [SERVER] Process exited with code %errorlevel%.
endlocal
pause
