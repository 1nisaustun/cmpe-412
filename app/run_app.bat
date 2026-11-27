@echo off
rem ============================================================================
rem  Intelligent Customer Support Email Router - start everything for the demo.
rem
rem  Double-click this file, or run from the repository root:   app\run_app.bat
rem  Opens two windows (API on port 8000, UI on port 8501) and the browser.
rem  To stop: close the two windows (or press Ctrl+C in each).
rem ============================================================================

rem Work from the repository root (the folder above this file).
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Create it first - see app\README.md, "Setup".
    pause
    exit /b 1
)

if not exist "artifacts\nlp\cmpe412_transformers" (
    echo [WARNING] Transformer models not found in artifacts\nlp\cmpe412_transformers.
    echo           The app will start, but DistilBERT and BERT will show as unavailable.
)

echo Starting the API (http://127.0.0.1:8000) ...
start "Email Router - API (port 8000)" .venv\Scripts\python.exe -m uvicorn app.backend.main:app --port 8000

rem Wait until the API answers (models are loaded at startup), at most ~60 s.
set /a tries=0
:wait_api
curl.exe -s -o nul http://127.0.0.1:8000/health && goto api_ready
set /a tries+=1
if %tries% geq 60 (
    echo [ERROR] The API did not start. Check the "Email Router - API" window for the error.
    pause
    exit /b 1
)
rem 1-second pause (ping works everywhere; 'timeout' fails without a console)
ping -n 2 127.0.0.1 >nul
goto wait_api

:api_ready
echo API is ready. Starting the user interface (http://localhost:8501) ...
start "Email Router - UI (port 8501)" .venv\Scripts\python.exe -m streamlit run app/frontend/streamlit_app.py

ping -n 5 127.0.0.1 >nul
start "" http://localhost:8501
echo.
echo The app is running. API documentation: http://127.0.0.1:8000/docs
echo Close the two server windows to stop it.
