"""
AI-Based Chatbot for Customer Support
MCA Mini Project — Real E-Commerce Version

File: chatbot.py
Features: Live order tracking, customer account lookup, real MySQL data
"""

import numpy as np
import random
import re
import mysql.connector
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

nltk.download("punkt",        quiet=True)
nltk.download("punkt_tab",    quiet=True)
nltk.download("wordnet",      quiet=True)
nltk.download("stopwords",    quiet=True)


# ─────────────────────────────────────────────────────────────
# 1. Intent Patterns for NLP Training
# ─────────────────────────────────────────────────────────────
INTENT_PATTERNS = {
    "greeting":      ["hello", "hi", "hey", "good morning", "good evening", "howdy", "hi there"],
    "goodbye":       ["bye", "goodbye", "see you", "later", "farewell", "take care", "exit"],
    "thanks":        ["thank you", "thanks", "thank you so much", "appreciate it", "that helped"],
    "order_status":  ["where is my order", "track my order", "order status", "check order",
                      "when will my order arrive", "order tracking", "has my order shipped",
                      "delivery status", "track", "my order"],
    "order_lookup":  ["order id", "order number", "ORD", "check order number",
                      "lookup order", "find my order", "order details"],
    "return_policy": ["return policy", "how to return", "refund policy", "can i return",
                      "exchange item", "money back", "return product", "want to return"],
    "payment_issue": ["payment failed", "payment issue", "card declined", "billing problem",
                      "payment not processed", "trouble paying", "transaction failed"],
    "account_issue": ["can't login", "forgot password", "reset password", "account locked",
                      "login issue", "unable to access account", "forgot my password"],
    "account_lookup":["my account", "my profile", "my details", "customer id", "my orders",
                      "account info", "my purchases", "order history"],
    "product_info":  ["product details", "what products", "features", "specifications",
                      "tell me about", "what do you sell", "product catalog"],
    "shipping_info": ["shipping cost", "delivery charges", "free shipping", "shipping time",
                      "delivery options", "express delivery", "delivery fee", "how long delivery"],
    "complaint":     ["complaint", "not satisfied", "unhappy", "damaged product",
                      "wrong item", "bad experience", "poor quality", "broken", "defective"],
    "human_agent":   ["talk to human", "speak to agent", "real person", "human support",
                      "connect me to agent", "customer service", "live agent", "escalate"],
}

FALLBACK_RESPONSES = [
    "I'm not sure I understand. Could you rephrase that? Or share your Order ID to track your order!",
    "I didn't quite catch that. Type your Order ID (e.g. ORD-2024-001) to track your order directly.",
    "Type 'agent' to speak with a human, or share your Order ID for instant order tracking!"
]


# ─────────────────────────────────────────────────────────────
# 2. Database Manager — Real E-Commerce Data
# ─────────────────────────────────────────────────────────────
class DatabaseManager:
    def __init__(self):
        try:
            self.conn = mysql.connector.connect(
                host     = "localhost",
                port     = 3306,
                user     = "root",
                password = "Charanit@2523",        # ← CHANGE to your MySQL password
                database = "chatbot_db"
            )
            self.cursor = self.conn.cursor(dictionary=True)
            print("✓ Database connected successfully!")
        except mysql.connector.Error as e:
            print(f"✗ Database connection failed: {e}")
            self.conn   = None
            self.cursor = None

    # ── Order Tracking ───────────────────────────────────────
    def get_order_by_id(self, order_id: str):
        """Fetch real order details by Order ID."""
        if not self.cursor:
            return None
        try:
            self.cursor.execute("""
                SELECT o.*, c.full_name, c.email, c.phone
                FROM orders o
                JOIN customers c ON o.customer_id = c.customer_id
                WHERE o.order_id = %s
            """, (order_id.upper().strip(),))
            return self.cursor.fetchone()
        except Exception as e:
            print(f"DB order lookup error: {e}")
            return None

    def get_orders_by_customer(self, customer_id: str):
        """Fetch all orders for a customer."""
        if not self.cursor:
            return []
        try:
            self.cursor.execute("""
                SELECT order_id, product_name, quantity, total_amount,
                       status, order_date, delivery_date
                FROM orders
                WHERE customer_id = %s
                ORDER BY order_date DESC
            """, (customer_id.upper().strip(),))
            return self.cursor.fetchall()
        except Exception as e:
            print(f"DB customer orders error: {e}")
            return []

    # ── Customer Lookup ──────────────────────────────────────
    def get_customer_by_id(self, customer_id: str):
        """Fetch customer account details."""
        if not self.cursor:
            return None
        try:
            self.cursor.execute(
                "SELECT * FROM customers WHERE customer_id = %s",
                (customer_id.upper().strip(),)
            )
            return self.cursor.fetchone()
        except Exception as e:
            print(f"DB customer lookup error: {e}")
            return None

    def get_customer_by_email(self, email: str):
        """Fetch customer by email."""
        if not self.cursor:
            return None
        try:
            self.cursor.execute(
                "SELECT * FROM customers WHERE email = %s",
                (email.lower().strip(),)
            )
            return self.cursor.fetchone()
        except Exception as e:
            print(f"DB email lookup error: {e}")
            return None

    # ── Responses ────────────────────────────────────────────
    def get_response(self, intent_name: str):
        """Fetch a random response for the given intent."""
        if not self.cursor:
            return None
        try:
            self.cursor.execute(
                "SELECT response FROM responses WHERE intent_name = %s",
                (intent_name,)
            )
            results = self.cursor.fetchall()
            if results:
                return random.choice(results)["response"]
        except Exception as e:
            print(f"DB get_response error: {e}")
        return None

    # ── Logging ──────────────────────────────────────────────
    def log_conversation(self, user_msg, bot_reply, intent, confidence, customer_id=None):
        if not self.cursor:
            return
        try:
            self.cursor.execute("""
                INSERT INTO conversations (customer_id, user_msg, bot_reply, intent, confidence)
                VALUES (%s, %s, %s, %s, %s)
            """, (customer_id, user_msg, bot_reply, intent, float(confidence)))
            self.conn.commit()
        except Exception as e:
            print(f"DB log error: {e}")

    def get_history(self):
        if not self.cursor:
            return []
        try:
            self.cursor.execute(
                "SELECT * FROM conversations ORDER BY timestamp DESC LIMIT 50"
            )
            rows = self.cursor.fetchall()
            for row in rows:
                if "timestamp" in row and row["timestamp"]:
                    row["timestamp"] = str(row["timestamp"])
            return rows
        except Exception as e:
            return []

    def close(self):
        if self.cursor: self.cursor.close()
        if self.conn:   self.conn.close()


# ─────────────────────────────────────────────────────────────
# 3. Response Builder — formats real data into chat messages
# ─────────────────────────────────────────────────────────────
class ResponseBuilder:

    @staticmethod
    def format_order(order: dict) -> str:
        """Format order data into a readable chat response."""
        status_emoji = {
            "Processing":       "⏳",
            "Shipped":          "🚚",
            "Out for Delivery": "🛵",
            "Delivered":        "✅",
            "Cancelled":        "❌",
            "Returned":         "↩️"
        }
        emoji = status_emoji.get(order["status"], "📦")

        delivery_info = ""
        if order["status"] == "Delivered" and order["delivery_date"]:
            delivery_info = f"\n📅 Delivered on: {order['delivery_date']}"
        elif order["delivery_date"]:
            delivery_info = f"\n📅 Expected delivery: {order['delivery_date']}"

        payment_info = ""
        if order["payment_status"] == "Refunded":
            payment_info = "\n💰 Refund has been processed."
        elif order["payment_status"] == "Pending":
            payment_info = "\n⚠️ Payment pending (COD on delivery)."

        return (
            f"📦 Order Details for {order['order_id']}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🛍️ Product: {order['product_name']}\n"
            f"🔢 Quantity: {order['quantity']}\n"
            f"💵 Amount: ₹{order['total_amount']:,.2f}\n"
            f"💳 Payment: {order['payment_method']}\n"
            f"{emoji} Status: {order['status']}\n"
            f"🔍 Tracking No: {order['tracking_number']}"
            f"{delivery_info}"
            f"{payment_info}\n"
            f"📍 Delivery to: {order['address'][:40]}..."
        )

    @staticmethod
    def format_customer(customer: dict, orders: list) -> str:
        """Format customer account info into a readable response."""
        order_summary = ""
        if orders:
            order_summary = f"\n\n🛒 Your Recent Orders:\n"
            for o in orders[:3]:
                date = str(o['order_date'])[:10] if o['order_date'] else "N/A"
                order_summary += f"• {o['order_id']} — {o['product_name'][:25]} [{o['status']}]\n"
        else:
            order_summary = "\n\n🛒 No orders found yet."

        joined = str(customer.get('joined_date', 'N/A'))

        return (
            f"👤 Account Details\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🆔 Customer ID: {customer['customer_id']}\n"
            f"👤 Name: {customer['full_name']}\n"
            f"📧 Email: {customer['email']}\n"
            f"📱 Phone: {customer['phone']}\n"
            f"📍 Location: {customer['city']}, {customer['state']}\n"
            f"📅 Member since: {joined}"
            f"{order_summary}"
        )

    @staticmethod
    def format_order_list(orders: list) -> str:
        """Format a list of orders."""
        if not orders:
            return "No orders found for this customer ID."
        result = f"📋 Order History ({len(orders)} orders)\n━━━━━━━━━━━━━━━━━━━━━━━━\n"
        for o in orders:
            date = str(o['order_date'])[:10] if o['order_date'] else "N/A"
            result += f"• {o['order_id']} | {o['product_name'][:20]} | ₹{o['total_amount']:,.0f} | {o['status']} | {date}\n"
        return result


# ─────────────────────────────────────────────────────────────
# 4. Text Preprocessor
# ─────────────────────────────────────────────────────────────
class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english")) - {
            "not", "no", "can", "cannot", "can't", "won't", "don't"
        }

    def clean(self, text: str) -> str:
        text   = text.lower().strip()
        text   = re.sub(r"[^a-z0-9\s]", "", text)
        tokens = nltk.word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens
                  if t not in self.stop_words]
        return " ".join(tokens)


# ─────────────────────────────────────────────────────────────
# 5. Intent Classifier
# ─────────────────────────────────────────────────────────────
class IntentClassifier:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer   = TfidfVectorizer(ngram_range=(1, 2), max_features=1000)
        self.label_enc    = LabelEncoder()
        self.model        = None
        self.tfidf_matrix = None
        self.all_patterns = []
        self.all_labels   = []
        self._prepare_data()
        self._build_and_train()

    def _prepare_data(self):
        for intent, patterns in INTENT_PATTERNS.items():
            for pattern in patterns:
                self.all_patterns.append(self.preprocessor.clean(pattern))
                self.all_labels.append(intent)

    def _build_and_train(self):
        X = self.vectorizer.fit_transform(self.all_patterns).toarray()
        self.tfidf_matrix = X
        y_enc = self.label_enc.fit_transform(self.all_labels)
        y     = tf.keras.utils.to_categorical(y_enc)
        n_cls = y.shape[1]

        self.model = Sequential([
            Dense(256, activation="relu", input_shape=(X.shape[1],)),
            BatchNormalization(), Dropout(0.4),
            Dense(128, activation="relu"), Dropout(0.3),
            Dense(64,  activation="relu"),
            Dense(n_cls, activation="softmax")
        ])
        self.model.compile(optimizer=Adam(0.001),
                           loss="categorical_crossentropy", metrics=["accuracy"])
        es = EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)
        self.model.fit(X, y, epochs=200, batch_size=8, verbose=0, callbacks=[es])
        print("✓ Model trained successfully!")

    def predict(self, text: str):
        cleaned = self.preprocessor.clean(text)
        vec     = self.vectorizer.transform([cleaned]).toarray()
        probs   = self.model.predict(vec, verbose=0)[0]
        nn_intent     = self.label_enc.classes_[np.argmax(probs)]
        nn_confidence = float(np.max(probs))
        sims          = cosine_similarity(vec, self.tfidf_matrix)[0]
        best_idx      = int(np.argmax(sims))
        tfidf_score   = float(sims[best_idx])
        tfidf_intent  = self.all_labels[best_idx]

        if nn_confidence > 0.70:
            return nn_intent, nn_confidence
        elif tfidf_score > 0.40:
            return tfidf_intent, tfidf_score
        else:
            return "fallback", 0.0


# ─────────────────────────────────────────────────────────────
# 6. Main Chatbot Engine
# ─────────────────────────────────────────────────────────────
class CustomerSupportBot:
    # Regex patterns to detect IDs in user messages
    ORDER_PATTERN    = re.compile(r'ORD[-\s]?\d{4}[-\s]?\d{3,}', re.IGNORECASE)
    CUSTOMER_PATTERN = re.compile(r'CUST\d{3,}', re.IGNORECASE)
    EMAIL_PATTERN    = re.compile(r'[\w.+-]+@[\w-]+\.[a-z]{2,}', re.IGNORECASE)

    def __init__(self):
        print("\nInitializing AI Chatbot (Real E-Commerce Mode)...")
        self.db           = DatabaseManager()
        self.classifier   = IntentClassifier()
        self.builder      = ResponseBuilder()
        self.conversation = []
        print("✓ Chatbot ready!\n")

    def _extract_order_id(self, text: str):
        m = self.ORDER_PATTERN.search(text)
        return m.group(0).replace(" ", "-").upper() if m else None

    def _extract_customer_id(self, text: str):
        m = self.CUSTOMER_PATTERN.search(text)
        return m.group(0).upper() if m else None

    def _extract_email(self, text: str):
        m = self.EMAIL_PATTERN.search(text)
        return m.group(0).lower() if m else None

    def get_response(self, user_input: str) -> dict:
        if not user_input.strip():
            return {"intent": "fallback", "confidence": 0.0,
                    "response": "Please type something!"}

        # ── Check for Order ID directly in message ──────────
        order_id = self._extract_order_id(user_input)
        if order_id:
            order = self.db.get_order_by_id(order_id)
            if order:
                response = self.builder.format_order(order)
                self.db.log_conversation(user_input, response, "order_lookup", 100.0, order.get("customer_id"))
                return {"intent": "order_lookup", "confidence": 100.0, "response": response}
            else:
                response = f"Sorry, I couldn't find Order ID '{order_id}'. Please check and try again."
                self.db.log_conversation(user_input, response, "order_lookup", 100.0)
                return {"intent": "order_lookup", "confidence": 100.0, "response": response}

        # ── Check for Customer ID directly in message ────────
        customer_id = self._extract_customer_id(user_input)
        if customer_id:
            customer = self.db.get_customer_by_id(customer_id)
            if customer:
                orders   = self.db.get_orders_by_customer(customer_id)
                response = self.builder.format_customer(customer, orders)
                self.db.log_conversation(user_input, response, "account_lookup", 100.0, customer_id)
                return {"intent": "account_lookup", "confidence": 100.0, "response": response}
            else:
                response = f"No account found for Customer ID '{customer_id}'. Please check and try again."
                self.db.log_conversation(user_input, response, "account_lookup", 100.0)
                return {"intent": "account_lookup", "confidence": 100.0, "response": response}

        # ── Check for email in message ───────────────────────
        email = self._extract_email(user_input)
        if email:
            customer = self.db.get_customer_by_email(email)
            if customer:
                orders   = self.db.get_orders_by_customer(customer["customer_id"])
                response = self.builder.format_customer(customer, orders)
                self.db.log_conversation(user_input, response, "account_lookup", 100.0, customer["customer_id"])
                return {"intent": "account_lookup", "confidence": 100.0, "response": response}

        # ── NLP Intent Classification ────────────────────────
        intent, confidence = self.classifier.predict(user_input)
        confidence_pct     = round(confidence * 100, 1)

        if intent == "order_status":
            response = "Sure! Please share your **Order ID** (format: ORD-2024-001) and I will fetch the live status for you!"
        elif intent == "account_lookup":
            response = "Please share your **Customer ID** (format: CUST001) or **registered email** and I will pull up your account details!"
        elif intent == "fallback":
            response = random.choice(FALLBACK_RESPONSES)
        else:
            response = self.db.get_response(intent)
            if not response:
                response = f"I can help you with {intent.replace('_', ' ')}. Could you provide more details?"

        self.db.log_conversation(user_input, response, intent, confidence_pct)
        self.conversation.append({
            "user": user_input, "bot": response,
            "intent": intent, "confidence": confidence_pct
        })

        return {"intent": intent, "confidence": confidence_pct, "response": response}

    def chat(self):
        print("=" * 60)
        print("   ShopEasy AI Support  |  Real E-Commerce Mode")
        print("=" * 60)
        print("Try: 'track my order' → then enter ORD-2024-001")
        print("Try: 'my account'     → then enter CUST001")
        print("Type 'quit' to exit.\n")
        while True:
            user = input("You: ").strip()
            if user.lower() in {"quit", "exit"}:
                print("Bot: Goodbye! Thank you for shopping with ShopEasy!")
                break
            result = self.get_response(user)
            print(f"\nBot: {result['response']}")
            print(f"     [Intent: {result['intent']} | Confidence: {result['confidence']}%]\n")


if __name__ == "__main__":
    bot = CustomerSupportBot()
    bot.chat()
