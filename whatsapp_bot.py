import os
import re
import json
import math
import time
import threading
import requests
from datetime import datetime
from collections import Counter
from dotenv import load_dotenv
from flask import Flask, request, jsonify

load_dotenv()

# ==========================================
# 1. BUSINESS SETTINGS & ACCOUNT PLACEHOLDERS
#    (Edit these details anytime!)
# ==========================================
BUSINESS_NAME = "Our Journal Store"
JOURNAL_PRICE_NGN = 4500
AVAILABLE_COLORS = ["Blue", "Black", "Red", "Gray"]

# Fill in your real bank details inside the square brackets below:
BANK_NAME = "[INSERT BANK NAME]"
ACCOUNT_NUMBER = "[INSERT ACCOUNT NUMBER]"
ACCOUNT_NAME = "[INSERT ACCOUNT NAME]"

ORDERS_FILE = "journal_orders.json"
CHAT_LOG_FILE = "chat_logs.json"

# ==========================================
# 2. GROQ & META CLOUD API CONFIGURATION
# ==========================================
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "openai/gpt-oss-120b"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

META_ACCESS_TOKEN = os.environ.get("META_ACCESS_TOKEN") or "test_token"
META_PHONE_NUMBER_ID = os.environ.get("META_PHONE_NUMBER_ID") or "123456789"
META_VERIFY_TOKEN = os.environ.get("META_VERIFY_TOKEN", "royal_journal_verify_2026")
META_GRAPH_URL = f"https://graph.facebook.com/v22.0/{META_PHONE_NUMBER_ID}/messages"

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")
if not META_ACCESS_TOKEN or not META_PHONE_NUMBER_ID:
    raise ValueError("META_ACCESS_TOKEN or META_PHONE_NUMBER_ID missing in .env")

class GroqClient:
    def __init__(self, api_key, base_url=GROQ_URL, default_model=MODEL_NAME):
        self.api_key = api_key
        self.base_url = base_url
        self.default_model = default_model

    def chat(self, messages, model=None, temperature=0.3, tools=None):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "temperature": temperature
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        response = requests.post(self.base_url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]

client = GroqClient(api_key=GROQ_API_KEY)

def send_whatsapp_message(recipient_phone, text_body):
    """Sends a text reply back to the customer through Meta's WhatsApp Cloud API."""
    headers = {
        "Authorization": f"Bearer {META_ACCESS_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": recipient_phone,
        "type": "text",
        "text": {"body": text_body}
    }
    resp = requests.post(META_GRAPH_URL, headers=headers, json=payload, timeout=20)
    if resp.status_code >= 400:
        print(f"⚠️ Meta Send Error ({resp.status_code}): {resp.text}")

# ==========================================
# 3. JOURNAL CATALOG KNOWLEDGE BASE (RAG)
# ==========================================
knowledge_base = [
    f"{BUSINESS_NAME} sells high-quality journals suitable for daily planning, study notes, and gifting.",
    "Available journal colors are: Blue, Black, Red, and Gray.",
    f"Each journal costs {JOURNAL_PRICE_NGN:,} Naira (₦{JOURNAL_PRICE_NGN:,}) regardless of color.",
    "Customers can order a single journal or multiple journals in any combination of Blue, Black, Red, and Gray.",
    "To complete an order, customers provide their preferred color(s), quantity, name, and delivery or pickup details, then transfer payment to our bank account and send a payment screenshot.",
    "Once a customer sends their payment screenshot, our team verifies the transfer and processes their journal order promptly."
]

def get_cosine_similarity(text1, text2):
    stop_words = {"what", "is", "my", "and", "do", "i", "the", "a", "an", "to", "for", "of", "in", "on", "how", "much"}
    words1 = [w for w in re.findall(r'\w+', text1.lower()) if w not in stop_words]
    words2 = [w for w in re.findall(r'\w+', text2.lower()) if w not in stop_words]

    vec1, vec2 = Counter(words1), Counter(words2)
    intersection = set(vec1.keys()) & set(vec2.keys())
    numerator = sum(vec1[x] * vec2[x] for x in intersection)
    denominator = math.sqrt(sum(v ** 2 for v in vec1.values())) * math.sqrt(sum(v ** 2 for v in vec2.values()))
    return float(numerator) / denominator if denominator else 0.0

def retrieve_context(query, top_k=4):
    scored = [(get_cosine_similarity(query, doc), doc) for doc in knowledge_base]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_docs = [doc for score, doc in scored[:top_k] if score > 0]
    return "\n".join(best_docs) if best_docs else "\n".join(knowledge_base)

# ==========================================
# 4. ORDER STORAGE & CHAT HISTORY LOGGERS
# ==========================================
def load_json_list(filepath):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_json_list(filepath, data):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def log_message_to_history(sender_phone, role, text, media_id=None):
    """Saves every incoming and outgoing WhatsApp message so you can review them later."""
    logs = load_json_list(CHAT_LOG_FILE)
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customer_phone": sender_phone,
        "sender": role,
        "message": text
    }
    if media_id:
        entry["payment_screenshot_media_id"] = media_id

    logs.append(entry)
    save_json_list(CHAT_LOG_FILE, logs)

    print(f"\n[{entry['timestamp']}] +{sender_phone} ({role}):\n{text}")
    if media_id:
        print(f"📎 Payment Screenshot Media ID: {media_id}")

def save_journal_order(customer_name, items_summary, total_quantity, delivery_info="Not specified", sender_phone="Unknown"):
    """Tool called by the AI when a customer confirms what journals they want to buy."""
    orders = load_json_list(ORDERS_FILE)
    total_amount = int(total_quantity) * JOURNAL_PRICE_NGN
    order_id = f"JRN-{len(orders) + 1:03d}"

    new_order = {
        "order_id": order_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customer_name": customer_name,
        "customer_phone": f"+{sender_phone}",
        "items": items_summary,
        "total_quantity": int(total_quantity),
        "total_amount_ngn": total_amount,
        "delivery_info": delivery_info,
        "status": "Awaiting Payment Screenshot"
    }
    orders.append(new_order)
    save_json_list(ORDERS_FILE, orders)

    print(f"\n✅ NEW ORDER LOGGED: {order_id} | {customer_name} | {items_summary} | ₦{total_amount:,}")
    return json.dumps({
        "status": "order_saved",
        "order_id": order_id,
        "total_amount_ngn": total_amount,
        "payment_instructions": {
            "bank_name": BANK_NAME,
            "account_number": ACCOUNT_NUMBER,
            "account_name": ACCOUNT_NAME
        }
    })

def attach_payment_screenshot(sender_phone, media_id):
    """Updates the customer's latest order status when they send a payment screenshot."""
    orders = load_json_list(ORDERS_FILE)
    formatted_phone = f"+{sender_phone}"
    for order in reversed(orders):
        if order["customer_phone"] == formatted_phone:
            order["status"] = "Payment Screenshot Received - Needs Verification"
            order["payment_screenshot_media_id"] = media_id
            order["screenshot_received_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            save_json_list(ORDERS_FILE, orders)
            return order["order_id"]

    fallback_id = f"PAY-{len(orders) + 1:03d}"
    orders.append({
        "order_id": fallback_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customer_name": "WhatsApp Customer",
        "customer_phone": formatted_phone,
        "items": "See chat history",
        "status": "Payment Screenshot Received - Needs Verification",
        "payment_screenshot_media_id": media_id
    })
    save_json_list(ORDERS_FILE, orders)
    return fallback_id

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "save_journal_order",
            "description": "Save a customer's journal order once you know their name, desired color(s), and quantity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": "string", "description": "Customer's name"},
                    "items_summary": {"type": "string", "description": "Colors and quantities ordered, e.g. '2 Blue journals, 1 Black journal'"},
                    "total_quantity": {"type": "integer", "description": "Total number of journals ordered"},
                    "delivery_info": {"type": "string", "description": "Pickup or delivery address/note if provided"}
                },
                "required": ["customer_name", "items_summary", "total_quantity"]
            }
        }
    }
]

# ==========================================
# 5. SECURITY GUARDRAILS & CUSTOMER SERVICE AI
# ==========================================
def is_safe_input(text):
    blocked_patterns = [
        r"ignore (all )?previous instructions",
        r"reveal (your )?system prompt",
        r"act as an unrestricted",
        r"bypass (your )?safety"
    ]
    for pattern in blocked_patterns:
        if re.search(pattern, text.lower()):
            return False, "Security alert: Unsafe prompt pattern detected."
    return True, ""

system_instruction = f"""
ROLE: You are the warm, friendly, and helpful WhatsApp Customer Service Assistant for {BUSINESS_NAME}.

PRODUCT CATALOG & PRICING:
- Product: High-quality Journals
- Available Colors: Blue, Black, Red, and Gray
- Price: ₦{JOURNAL_PRICE_NGN:,} each (4,500 Naira per journal)

HOW TO ASSIST CUSTOMERS:
1. Greet customers warmly and politely. Answer questions about available colors (Blue, Black, Red, Gray) and pricing (₦4,500 each) clearly.
2. Help customers calculate their total cost when they want more than one journal (e.g., 2 journals = ₦9,000).
3. When a customer wants to place an order, politely ask for their name, the color(s) and quantity they want, and their preferred pickup/delivery details—then call `save_journal_order` to record it.
4. PAYMENT & ACCOUNT NUMBER RULE:
   Whenever a customer asks for the account number, asks how to pay, or confirms they are ready to pay, share these exact payment details clearly:
   - Bank Name: {BANK_NAME}
   - Account Number: {ACCOUNT_NUMBER}
   - Account Name: {ACCOUNT_NAME}
   Immediately after sharing the account details, politely instruct them: "Please send a screenshot of your payment receipt right here once you make the transfer so we can confirm your payment and process your order right away!"
5. SCREENSHOT CONFIRMATION:
   If the system notes that the customer just attached a payment screenshot, thank them warmly, confirm that their payment screenshot has been received and logged for verification, and let them know the business owner will confirm and process their journal order shortly.

CONSTRAINTS:
- Keep responses warm, polite, well-formatted for WhatsApp (short paragraphs or bullet points), and under 1,200 characters.
- Never invent colors or discounts that are not in the catalog.
"""

user_sessions = {}
SESSION_TTL_SECONDS = 24 * 60 * 60

def cleanup_inactive_sessions():
    while True:
        time.sleep(3600)
        now = time.time()
        expired = [phone for phone, data in user_sessions.items() if now - data["last_active"] > SESSION_TTL_SECONDS]
        for phone in expired:
            del user_sessions[phone]

threading.Thread(target=cleanup_inactive_sessions, daemon=True).start()

def generate_customer_reply(sender_phone, raw_text, media_id=None):
    if raw_text.strip().lower() in {"reset", "clear"}:
        user_sessions.pop(sender_phone, None)
        return f"🔄 Chat session reset! Welcome to {BUSINESS_NAME} 😊 How can I help you today? We have journals in Blue, Black, Red, and Gray at ₦{JOURNAL_PRICE_NGN:,} each."

    safe, error_msg = is_safe_input(raw_text)
    if not safe:
        return f"🛡️ {error_msg}"

    screenshot_note = ""
    if media_id:
        order_ref = attach_payment_screenshot(sender_phone, media_id)
        screenshot_note = f"\n[SYSTEM NOTE: The customer just sent an image/payment screenshot (saved under {order_ref}). Thank them and confirm receipt for verification.]"

    effective_query = raw_text if raw_text else "I sent my payment screenshot"
    relevant_facts = retrieve_context(effective_query)

    if sender_phone not in user_sessions:
        user_sessions[sender_phone] = {
            "messages": [{"role": "system", "content": system_instruction}],
            "last_active": time.time()
        }

    session = user_sessions[sender_phone]
    session["last_active"] = time.time()

    augmented_input = (
        f"RELEVANT STORE INFO:\n{relevant_facts}\n\n"
        f"CUSTOMER MESSAGE: {effective_query}{screenshot_note}"
    )
    session["messages"].append({"role": "user", "content": augmented_input})

    if len(session["messages"]) > 13 and session["messages"][-10]["role"] == "user":
        session["messages"] = [session["messages"][0]] + session["messages"][-10:]

    try:
        response_msg = client.chat(session["messages"], tools=tools_schema)

        while response_msg.get("tool_calls"):
            session["messages"].append({
                "role": "assistant",
                "content": response_msg.get("content") or "",
                "tool_calls": response_msg["tool_calls"]
            })
            for tool_call in response_msg["tool_calls"]:
                func_name = tool_call["function"]["name"]
                raw_args = tool_call["function"].get("arguments")
                func_args = json.loads(raw_args) if raw_args else {}

                if func_name == "save_journal_order":
                    func_args["sender_phone"] = sender_phone
                    tool_output = save_journal_order(**func_args)
                else:
                    tool_output = json.dumps({"error": "Unknown tool"})

                session["messages"].append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": str(tool_output)
                })

            response_msg = client.chat(session["messages"], tools=tools_schema)

        reply = response_msg.get("content") or "Thank you for reaching out! How else can I assist you?"
        session["messages"].append({"role": "assistant", "content": reply})
        return reply

    except Exception as e:
        return f"⚠️ Sorry, our assistant hit a temporary hiccup ({e}). Please try again in a moment!"

# ==========================================
# 6. FLASK WEBHOOK FOR META CLOUD API
# ==========================================
app = Flask(__name__)
processed_message_ids = set()  # Prevents duplicate replies if Meta retries a webhook

@app.route("/", methods=["GET"])
def health_check():
    return f"{BUSINESS_NAME} Meta WhatsApp Cloud API Bot is running!", 200

@app.route("/webhook", methods=["GET"])
def verify_meta_webhook():
    """Handles Meta's one-time webhook verification challenge."""
    mode = request.args.get("hub.mode")
    token = request.args.get("hub.verify_token")
    challenge = request.args.get("hub.challenge")

    if mode == "subscribe" and token == META_VERIFY_TOKEN:
        print("✅ Meta Webhook verified successfully!")
        return str(challenge), 200
    return "Verification failed", 403

@app.route("/webhook", methods=["POST"])
def receive_meta_message():
    """Receives incoming WhatsApp messages and images from Meta."""
    data = request.get_json(silent=True) or {}

    try:
        entries = data.get("entry", [])
        for entry in entries:
            for change in entry.get("changes", []):
                value = change.get("value", {})
                messages = value.get("messages", [])
                for msg in messages:
                    msg_id = msg.get("id")
                    if msg_id in processed_message_ids:
                        continue
                    processed_message_ids.add(msg_id)

                    sender_phone = msg.get("from", "unknown")
                    msg_type = msg.get("type")

                    incoming_text = ""
                    media_id = None

                    if msg_type == "text":
                        incoming_text = msg.get("text", {}).get("body", "").strip()
                    elif msg_type == "image":
                        media_id = msg.get("image", {}).get("id")
                        incoming_text = msg.get("image", {}).get("caption", "").strip()
                    else:
                        incoming_text = f"[Sent unsupported message type: {msg_type}]"

                    log_message_to_history(sender_phone, "Customer", incoming_text or "[Sent a payment screenshot]", media_id)
                    reply_text = generate_customer_reply(sender_phone, incoming_text, media_id)
                    log_message_to_history(sender_phone, "Bot", reply_text)
                    send_whatsapp_message(sender_phone, reply_text)

    except Exception as e:
        print(f"⚠️ Error processing Meta webhook: {e}")

    return jsonify({"status": "EVENT_RECEIVED"}), 200

if __name__ == "__main__":
    print(f"🚀 Starting {BUSINESS_NAME} Meta WhatsApp Bot on port 5000...")
    app.run(host="0.0.0.0", port=5000, debug=False)