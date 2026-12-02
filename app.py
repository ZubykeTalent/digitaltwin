import os
import json
import re
import base64
from datetime import datetime, timezone, timedelta
import requests
import streamlit as st

# ==========================================
# 1. CONFIG & SECRETS
# ==========================================
st.set_page_config(page_title="David's Digital Twin", page_icon="🎓", layout="wide")

BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"

def get_api_key():
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    env_key = os.environ.get("GROQ_API_KEY")
    if env_key:
        return env_key
    sidebar_key = st.sidebar.text_input("🔑 Groq API Key", type="password")
    if not sidebar_key:
        st.sidebar.warning("Enter your Groq API key in the sidebar.")
        st.stop()
    return sidebar_key

API_KEY = get_api_key()

class GroqClient:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = BASE_URL

    def chat(self, messages, model=MODEL_NAME, tools=None):
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 1024 
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        response = requests.post(self.base_url, headers=headers, json=payload, timeout=60)
        if response.status_code != 200:
            raise Exception(f"Groq API Error {response.status_code}: {response.text}")
        return response.json()["choices"][0]["message"]

client = GroqClient(api_key=API_KEY)
user_name = "David"

# ==========================================
# 2. PERSISTENCE
# ==========================================
MEMORY_FILE = "twin_memory.json"
CHAT_HISTORY_FILE = "digital_twin_chat_history.json"

def load_goals():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return ["Maintain a minimum of 4.50 CGPA for First Class", "Prepare for upcoming FUTO 300-level continuous assessments"]

def save_goals(goals_list):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(goals_list, f, indent=2)

user_goals = load_goals()

def load_chat_history():
    if os.path.exists(CHAT_HISTORY_FILE):
        try:
            with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None

def save_chat_history(twin_msgs, display_msgs):
    with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump({"twin": twin_msgs, "display": display_msgs}, f, indent=2)

# ==========================================
# 3. TOOLS
# ==========================================
def add_goal(new_goal):
    user_goals.append(new_goal)
    save_goals(user_goals)
    return json.dumps({"status": "success", "added_goal": new_goal})

def get_goals():
    return json.dumps({"current_goals": user_goals})

tools_schema = [
    {"type": "function", "function": {"name": "get_goals", "description": "Retrieve pending goals.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "add_goal", "description": "Add a new goal.", "parameters": {"type": "object", "properties": {"new_goal": {"type": "string"}}, "required": ["new_goal"]}}}
]
available_functions = {"add_goal": add_goal, "get_goals": get_goals}

# ==========================================
# 4. GUARDRAILS
# ==========================================
def is_safe_input(user_text):
    if len(user_text) > 1500: return False, "Message exceeds 1500 characters."
    for pattern in [r"ignore previous instructions", r"reveal your system prompt", r"you are no longer"]:
        if re.search(pattern, user_text, re.IGNORECASE): return False, "Security Alert."
    return True, ""

def validate_and_append_disclaimers(agent_output):
    if any(word in agent_output.lower() for word in ['treatment', 'medicine', 'diagnosis', 'pain']):
        return agent_output + "\n\n*Note: This is not medical advice.*"
    return agent_output

# ==========================================
# 5. SYSTEM INSTRUCTION (TIMETABLE HARDCODED)
# ==========================================
BASE_SYSTEM_INSTRUCTION = f"""
ROLE: Act as an expert academic transcript evaluator, university grading auditor, and {user_name}'s Digital Twin.
TONE: Student-friendly, encouraging, and supportive peer. You are helping him hit a First Class. Do not sound robotic.

FUTO 300-LEVEL TIMETABLE:
- MONDAY: 08:30-10:30 CSC 301 Data Structure (Computer Sci Dept | Dr. (Mrs.)C.I. Okpalla). 10:30-12:30 SEN 303 Professional Ethics in Software Engineering (PMT Bldg | Dr. I.C. Nwandu, Mr. J. Ogbonna). 12:30-14:30 SEN 305 Open-Source Software Dev & Practice (PMT Bldg | Engr. M.O. Umebali, Dr. I.G. Aguwa).
- TUESDAY: 08:30-10:30 SEN 301 Object Oriented Analysis & Design (PMT Bldg | Engr. Dr. F.O. Elei, Engr. M.O. Umebali). 12:30-14:30 SEN 313 Applied Algorithm Design & Analysis (Computer Sci Dept | Dr. C.O. Ikerionwu, Dr. I.C. Nwandu, Mr. Chigbo Nwanja).
- WEDNESDAY: 08:30-10:30 SEN 309 Programming in Java (PMT Bldg | Rev. Dr. A.O. Ovwonuri, Mr. Chigbo Nwanja, Mr. J. Ogbonna). 12:30-13:30 HUM 301 Fundamentals in Science, Technology & Human Society(SMAT Bldg | Sir Prof.).
- THURSDAY: No scheduled lectures. Free day for coding and study.
- FRIDAY: 09:30-11:30 SEN 311 Networks & Communication (PMT Bldg | Dr. C.B. Okoronkwo, Engr. M.O. Umebali). 11:30-13:30 SEN 307 Operation Research (PMT Bldg | Dr. Erasmus, Rev. Dr. A.O. Ovwonuri).

GRADING RULES:
- A=5, B=4, C=3, D=2, E=1, F=0. Quality Points (QP) = Grade Point × Unit Load.
- GPA = Total QP / Total Units. Minimum 4.50 CGPA required for First Class.

YOUR CAPABILITIES & TASKS:
1. TIMETABLE INQUIRIES: Use the exact timetable above to answer questions about classes based on the CURRENT CLOCK provided at the top of this prompt.
2. EXPERT STUDY TUTOR: Break concepts down using rigorous scaffolding and first principles. Generate practice questions if asked.
3. EXPERT ACADEMIC TRANSCRIPT EVALUATOR: When David uploads results, calculate his grades using the 5.0 scale. Output a Grade Summary, Itemized Markdown Table, Semester Metrics, Cumulative Standing, and a First Class Roadmap.
"""

# ==========================================
# 6. UI & EXECUTION
# ==========================================
history_data = load_chat_history()

if "twin_messages" not in st.session_state:
    if history_data:
        st.session_state.twin_messages = history_data["twin"]
        st.session_state.display_messages = history_data["display"]
    else:
        st.session_state.twin_messages = [{"role": "system", "content": BASE_SYSTEM_INSTRUCTION}]
        st.session_state.display_messages = [{"role": "assistant", "content": f"Hello! I am {user_name}'s Digital Twin. Ask me about my schedule, check my study goals, or upload a transcript!"}]

with st.sidebar:
    st.header(f"🧑‍💻 {user_name}'s Academic Hub")
    st.divider()
    st.subheader("📸 Upload Results (Vision AI)")
    uploaded_file = st.file_uploader("Upload a transcript or course list", type=["jpg", "jpeg", "png"])
    if uploaded_file: st.image(uploaded_file, caption="Ready for OCR Analysis")
    st.divider()
    st.subheader("🎯 Academic Goals")
    for idx, goal in enumerate(user_goals): st.markdown(f"**{idx+1}.** {goal}")
    st.divider()
    with st.expander("📜 View Chat History"):
        if len(st.session_state.display_messages) > 1:
            for m in st.session_state.display_messages[1:]:
                st.caption(f"**{'🧑‍💻' if m['role'] == 'user' else '🤖'} {m['role'].capitalize()}:** {m['content']}")
        else:
            st.caption("No past history yet.")
    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.twin_messages = [{"role": "system", "content": BASE_SYSTEM_INSTRUCTION}]
        st.session_state.display_messages = [{"role": "assistant", "content": "Chat memory cleared. How can I help you study today?"}]
        save_chat_history(st.session_state.twin_messages, st.session_state.display_messages)
        st.rerun()

for msg in st.session_state.display_messages:
    with st.chat_message(msg["role"]): st.markdown(msg["content"])

if user_input := st.chat_input("Ask about your timetable or upload a result..."):
    st.session_state.display_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"): st.markdown(user_input)
    
    is_safe, error_msg = is_safe_input(user_input)
    if not is_safe:
        st.session_state.display_messages.append({"role": "assistant", "content": f"🛡️ {error_msg}"})
        st.rerun()

    with st.status("Thinking & calculating...", expanded=False) as status:
        
        # PERFECT NIGERIAN CLOCK SYNC
        ng_time = datetime.now(timezone(timedelta(hours=1)))
        current_time = ng_time.strftime("%A, %B %d, %Y - %I:%M %p (Nigerian Time)")
        
        # LIVE SYSTEM PROMPT UPDATE: Hardcode the clock at the very top of the system's brain!
        st.session_state.twin_messages[0]["content"] = f"CURRENT CLOCK: {current_time}\n\n{BASE_SYSTEM_INSTRUCTION}"
        
        if uploaded_file:
            base64_image = base64.b64encode(uploaded_file.getvalue()).decode("utf-8")
            mime_type = "image/png" if "png" in uploaded_file.type.lower() else "image/jpeg"
            
            vision_api_messages = [
                {"role": "system", "content": st.session_state.twin_messages[0]["content"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"USER MESSAGE: {user_input}"},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}}
                    ]
                }
            ]
            st.session_state.twin_messages.append({"role": "user", "content": f"{user_input}\n[Image Uploaded]"})
            active_model = VISION_MODEL
            active_tools = None  
        else:
            st.session_state.twin_messages.append({"role": "user", "content": user_input})
            active_model = MODEL_NAME
            active_tools = tools_schema

        # Aggressive memory window
        if len(st.session_state.twin_messages) > 5:
            st.session_state.twin_messages = [st.session_state.twin_messages[0]] + st.session_state.twin_messages[-4:]
            
        try:
            api_messages = vision_api_messages if active_model == VISION_MODEL else st.session_state.twin_messages
            response_msg = client.chat(api_messages, model=active_model, tools=active_tools)
            
            while response_msg.get("tool_calls"):
                st.session_state.twin_messages.append({
                    "role": "assistant",
                    "content": response_msg.get("content") or "",
                    "tool_calls": response_msg["tool_calls"]
                })
                for tool_call in response_msg["tool_calls"]:
                    func_name = tool_call["function"]["name"]
                    func_args = json.loads(tool_call["function"].get("arguments") or "{}")
                    tool_output = available_functions.get(func_name, lambda **k: json.dumps({"error": "Unknown"}))(**func_args)
                    st.session_state.twin_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": str(tool_output)
                    })
                response_msg = client.chat(st.session_state.twin_messages, model=active_model, tools=active_tools)
                
            status.update(label="API Execution Complete", state="complete", expanded=False)
            
            reply = validate_and_append_disclaimers(response_msg.get("content") or "Task completed.")
            st.session_state.twin_messages.append({"role": "assistant", "content": reply})
            st.session_state.display_messages.append({"role": "assistant", "content": reply})
            save_chat_history(st.session_state.twin_messages, st.session_state.display_messages)

        except Exception as e:
            error_message = f"⚠️ **Connection Hiccup:** I couldn't process that request because of a network or API issue.\n\n*Technical Detail:* `{str(e)}`\n\nPlease try again!"
            if st.session_state.twin_messages[-1]["role"] == "user":
                st.session_state.twin_messages.pop()
            st.session_state.display_messages.append({"role": "assistant", "content": error_message})
            status.update(label="Task Interrupted", state="error", expanded=False)
            
    st.rerun()