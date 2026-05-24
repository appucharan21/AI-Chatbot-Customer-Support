@echo off
echo ============================================================
echo   AI-Based Chatbot for Customer Support - MCA Mini Project
echo ============================================================
echo.

echo [1/4] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate

echo [2/4] Installing dependencies...
pip install -r requirements.txt

echo [3/4] Starting Flask server...
cd backend
start python app.py

echo [4/4] Opening browser...
timeout /t 4
start http://localhost:5000

echo.
echo ============================================================
echo   Server running at: http://localhost:5000
echo   Press Ctrl+C in the server window to stop
echo ============================================================
