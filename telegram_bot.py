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
import telebot

load_dotenv()

# ==========================================
# 1. BUSINESS SETTINGS & ACCOUNT PLACEHOLDERS
# ==========================================
BUSINESS_NAME = "David's Journal"
JOURNAL_PRICE_NGN = 4500
AVAILABLE_COLORS = ["Blue", "Black", "Red", "Gray"]

BANK_NAME = "Monie Point"
ACCOUNT_NUMBER = "8136110314"
ACCOUNT_NAME = "Izuchukwu David"

ORDERS_FILE = "journal_orders.json"
CHAT_LOG_FILE = "chat_logs.json"

# ==========================================
# 2. GROQ & TELEGRAM CONFIGURATION
# ==========================================
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "openai/gpt-oss-120b"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")

if not GROQ_API_KEY or not TELEGRAM_BOT_TOKEN:
    raise ValueError("GROQ_API_KEY or TELEGRAM_BOT_TOKEN missing in .env")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)

class GroqClient:
    def __init__(self, api_key, base_url=GROQ_URL, default_model=MODEL_NAME):
        self.api_key = api_key
        self.base_url = base_url
        self.default_model = default_model

    def chat(self, messages, model=None, temperature=0.3, tools=None):
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": model or self.default_model, "messages": messages, "temperature": temperature}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        response = requests.post(self.base_url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]

client = GroqClient(api_key=GROQ_API_KEY)

# ==========================================
# 3. KNOWLEDGE BASE & HELPERS (RAG)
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
    stop_words = {"what", "is", "my", "and", "do", "i", "the", "a", "an", "to", "for", "of", "in", "on"}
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
# 4. ORDER STORAGE & LOGGING
# ==========================================
def load_json_list(filepath):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_json_list(filepath, data):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def log_message_to_history(sender_id, sender_name, role, text, media_url=None):
    logs = load_json_list(CHAT_LOG_FILE)
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customer_id": sender_id,
        "customer_name": sender_name,
        "sender": role,
        "message": text
    }
    if media_url:
        entry["payment_screenshot_url"] = media_url

    logs.append(entry)
    save_json_list(CHAT_LOG_FILE, logs)
    
    print(f"\n[{entry['timestamp']}] {sender_name} ({role}):\n{text}")
    if media_url:
        print(f"📎 Screenshot Saved: {media_url}")

def save_journal_order(customer_name, items_summary, total_quantity, delivery_info="Not specified", sender_id="Unknown"):
    orders = load_json_list(ORDERS_FILE)
    total_amount = int(total_quantity) * JOURNAL_PRICE_NGN
    order_id = f"JRN-{len(orders) + 1:03d}"

    new_order = {
        "order_id": order_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customer_name": customer_name,
        "telegram_id": sender_id,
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
        "payment_instructions": {"bank_name": BANK_NAME, "account_number": ACCOUNT_NUMBER, "account_name": ACCOUNT_NAME}
    })

def attach_payment_screenshot(sender_id, media_url):
    orders = load_json_list(ORDERS_FILE)
    for order in reversed(orders):
        if order.get("telegram_id") == sender_id:
            order["status"] = "Payment Screenshot Received - Needs Verification"
            order["payment_screenshot_url"] = media_url
            order["screenshot_received_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            save_json_list(ORDERS_FILE, orders)
            return order["order_id"]

    fallback_id = f"PAY-{len(orders) + 1:03d}"
    orders.append({
        "order_id": fallback_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customer_name": "Telegram Customer",
        "telegram_id": sender_id,
        "items": "See chat history",
        "status": "Payment Screenshot Received - Needs Verification",
        "payment_screenshot_url": media_url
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
                    "customer_name": {"type": "string"},
                    "items_summary": {"type": "string"},
                    "total_quantity": {"type": "integer"},
                    "delivery_info": {"type": "string"}
                },
                "required": ["customer_name", "items_summary", "total_quantity"]
            }
        }
    }
]

# ==========================================
# 5. BOT AI LOGIC
# ==========================================
system_instruction = f"""
ROLE: You are the warm, friendly, and helpful Telegram Customer Service Assistant for {BUSINESS_NAME}.

PRODUCT CATALOG & PRICING:
- Product: High-quality Journals
- Available Colors: Blue, Black, Red, and Gray
- Price: ₦{JOURNAL_PRICE_NGN:,} each (4,500 Naira per journal)

HOW TO ASSIST CUSTOMERS:
1. Greet customers warmly. Answer questions about available colors and pricing clearly.
2. Help calculate total costs (e.g., 2 journals = ₦9,000).
3. When they want to order, ask for their name, color(s)/quantity, and pickup/delivery details—then call `save_journal_order`.
4. PAYMENT RULE: When a customer is ready to pay, share these EXACT details:
   - Bank Name: {BANK_NAME}
   - Account Number: {ACCOUNT_NUMBER}
   - Account Name: {ACCOUNT_NAME}
   Tell them: "Please send a screenshot of your payment receipt right here so we can process your order!"
5. SCREENSHOTS: If the system notes they attached a screenshot, thank them and confirm it is being verified.
Keep responses warm, short, and formatted nicely.
"""

user_sessions = {}

def generate_customer_reply(sender_id, raw_text, media_url=None):
    if raw_text.strip().lower() in {"/start", "reset", "clear"}:
        user_sessions.pop(sender_id, None)
        return f"Hello! 👋 Welcome to {BUSINESS_NAME}. How can I help you today? We have beautiful journals in Blue, Black, Red, and Gray for ₦{JOURNAL_PRICE_NGN:,} each."

    screenshot_note = ""
    if media_url:
        order_ref = attach_payment_screenshot(sender_id, media_url)
        screenshot_note = f"\n[SYSTEM NOTE: Customer sent a payment screenshot (saved as {order_ref}). Thank them and confirm receipt.]"

    effective_query = raw_text if raw_text else "I sent my payment screenshot"
    relevant_facts = retrieve_context(effective_query)

    if sender_id not in user_sessions:
        user_sessions[sender_id] = {"messages": [{"role": "system", "content": system_instruction}]}

    session = user_sessions[sender_id]
    augmented_input = f"RELEVANT INFO:\n{relevant_facts}\n\nCUSTOMER: {effective_query}{screenshot_note}"
    session["messages"].append({"role": "user", "content": augmented_input})

    if len(session["messages"]) > 13:
        session["messages"] = [session["messages"][0]] + session["messages"][-10:]

    try:
        response_msg = client.chat(session["messages"], tools=tools_schema)
        while response_msg.get("tool_calls"):
            session["messages"].append({"role": "assistant", "content": response_msg.get("content") or "", "tool_calls": response_msg["tool_calls"]})
            for tool_call in response_msg["tool_calls"]:
                func_args = json.loads(tool_call["function"].get("arguments") or "{}")
                if tool_call["function"]["name"] == "save_journal_order":
                    func_args["sender_id"] = sender_id
                    tool_output = save_journal_order(**func_args)
                else:
                    tool_output = json.dumps({"error": "Unknown tool"})
                session["messages"].append({"role": "tool", "tool_call_id": tool_call["id"], "content": str(tool_output)})
            response_msg = client.chat(session["messages"], tools=tools_schema)

        reply = response_msg.get("content") or "Thank you for reaching out!"
        session["messages"].append({"role": "assistant", "content": reply})
        return reply

    except Exception as e:
        return "⚠️ Sorry, I'm experiencing a quick network hiccup. Give me a moment and try again!"

# ==========================================
# 6. TELEGRAM MESSAGE RECEIVER
# ==========================================
@bot.message_handler(content_types=['text', 'photo'])
def handle_incoming_message(message):
    sender_id = str(message.chat.id)
    sender_name = message.from_user.first_name or "Customer"
    
    # Show "typing..." status in the Telegram app while Groq thinks
    bot.send_chat_action(sender_id, 'typing')

    incoming_text = message.text or message.caption or ""
    media_url = None

    if message.photo:
        file_info = bot.get_file(message.photo[-1].file_id)
        media_url = f"https://api.telegram.org/file/bot{TELEGRAM_BOT_TOKEN}/{file_info.file_path}"
        if not incoming_text:
            incoming_text = "[Sent an image/payment screenshot]"

    log_message_to_history(sender_id, sender_name, "Customer", incoming_text, media_url)
    reply_text = generate_customer_reply(sender_id, incoming_text, media_url)
    log_message_to_history(sender_id, sender_name, "Bot", reply_text)
    
    bot.reply_to(message, reply_text)

if __name__ == "__main__":
    print(f"🚀 Starting {BUSINESS_NAME} Telegram Bot...")
    print("Listening for messages... (Press Ctrl+C to stop)")
    bot.infinity_polling()