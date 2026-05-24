#!/bin/bash
echo "============================================================"
echo "  AI-Based Chatbot for Customer Support - MCA Mini Project"
echo "============================================================"

echo "[1/4] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo "[2/4] Installing dependencies..."
pip install -r requirements.txt

echo "[3/4] Starting Flask server..."
cd backend
python app.py &

echo "[4/4] Opening browser in 4 seconds..."
sleep 4
xdg-open http://localhost:5000 2>/dev/null || open http://localhost:5000 2>/dev/null

echo ""
echo "Server running at: http://localhost:5000"
echo "Press Ctrl+C to stop."
wait
