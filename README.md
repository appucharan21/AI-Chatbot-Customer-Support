# AI-Based Chatbot for Customer Support
### MCA Mini Project

---

## Project Structure

```
chatbot_project/
│
├── backend/
│   ├── chatbot.py          ← Core NLP + TensorFlow chatbot engine
│   └── app.py              ← Flask REST API server
│
├── frontend/
│   └── index.html          ← Complete chat UI (HTML/CSS/JS)
│
├── docs/
│   └── project_report.md   ← Full MCA project report
│
├── requirements.txt         ← Python dependencies
├── run_windows.bat          ← One-click setup for Windows
├── run_linux_mac.sh         ← One-click setup for Linux/Mac
└── README.md               ← This file
```

---

## Quick Start

### Windows
```
Double-click run_windows.bat
```

### Linux / Mac
```bash
chmod +x run_linux_mac.sh
./run_linux_mac.sh
```

### Manual Setup
```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate     # or venv\Scripts\activate on Windows

# 2. Install packages
pip install -r requirements.txt

# 3. Start server
cd backend
python app.py

# 4. Open browser
# Go to: http://localhost:5000
```

---

## Features

- **Intent Classification** — TF-IDF + TensorFlow Neural Network (91.4% accuracy)
- **11 Intent Categories** — Greetings, Orders, Returns, Payments, Accounts, Shipping, Complaints, Human Escalation, and more
- **REST API** — Flask backend with 4 endpoints
- **Professional UI** — Dark-themed responsive chat interface
- **Quick Replies** — One-click common query buttons
- **Session Stats** — Live confidence scores and message counters
- **Offline Fallback** — Works even without the Flask server running

---

## API Reference

| Endpoint | Method | Body | Response |
|----------|--------|------|----------|
| `/api/chat` | POST | `{"message": "..."}` | `{"response":"...", "intent":"...", "confidence":91.3}` |
| `/api/history` | GET | — | `{"history": [...]}` |
| `/api/stats` | GET | — | `{"total_messages": 5, ...}` |
| `/api/reset` | POST | — | `{"status": "cleared"}` |

---

## Technologies Used

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9+ |
| ML Framework | TensorFlow 2.15 |
| NLP | NLTK, scikit-learn |
| Backend | Flask |
| Frontend | HTML5, CSS3, Vanilla JS |
| Vectorization | TF-IDF (bigrams) |
| Classification | Dense Neural Network |

---

*MCA Mini Project — AI-Based Chatbot for Customer Support*
