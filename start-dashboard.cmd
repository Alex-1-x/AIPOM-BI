@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The local Python environment is missing. See README.md.
    pause
    exit /b 1
)
if not exist ".runtime" mkdir ".runtime"
set "MPLCONFIGDIR=%CD%\.runtime\matplotlib"
set "TEMP=%CD%\.runtime"
set "TMP=%CD%\.runtime"
echo Open http://127.0.0.1:8501 in your browser.
echo Press Ctrl+C in this window to stop the server.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
if errorlevel 1 pause
