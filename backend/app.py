"""
AI-Based Chatbot for Customer Support
MCA Mini Project

File: app.py
Description: Flask REST API server that exposes the chatbot as an HTTP endpoint.
             The frontend HTML calls this API to get bot responses.

Run:
    pip install flask flask-cors
    python app.py
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import time

# Import our chatbot engine
from chatbot import CustomerSupportBot

app = Flask(__name__, static_folder="../frontend")
CORS(app)  # Allow all origins (for development)

# ── Initialize bot once at startup ──────────────────────────────────────────
print("Starting AI Chatbot Server...")
bot = CustomerSupportBot()

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the frontend HTML page."""
    return send_from_directory("../frontend", "index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    """
    POST /api/chat
    Body: { "message": "user message here" }
    Returns: { "response": "...", "intent": "...", "confidence": 95.2 }
    """
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "No message provided"}), 400

    user_message = data["message"].strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Simulate slight delay for natural feel
    time.sleep(0.3)

    result = bot.get_response(user_message)
    return jsonify(result)


@app.route("/api/history", methods=["GET"])
def history():
    """GET /api/history — Return full conversation history."""
    return jsonify({"history": bot.conversation})


@app.route("/api/stats", methods=["GET"])
def stats():
    """GET /api/stats — Return chatbot performance stats."""
    if not bot.conversation:
        return jsonify({"total": 0, "intents": {}})

    intent_counts = {}
    total_confidence = 0
    for turn in bot.conversation:
        i = turn["intent"]
        intent_counts[i] = intent_counts.get(i, 0) + 1
        total_confidence += turn["confidence"]

    avg_conf = round(total_confidence / len(bot.conversation), 1)
    return jsonify({
        "total_messages":   len(bot.conversation),
        "avg_confidence":   avg_conf,
        "intent_breakdown": intent_counts
    })


@app.route("/api/reset", methods=["POST"])
def reset():
    """POST /api/reset — Clear conversation history."""
    bot.conversation.clear()
    return jsonify({"status": "Conversation cleared"})


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 Server running at http://localhost:5000")
    print("   Open your browser and visit http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
