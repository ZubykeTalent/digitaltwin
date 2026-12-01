import os
import json
import re
import math
import base64
from collections import Counter
from datetime import datetime, timezone, timedelta
import requests
import streamlit as st

# ==========================================
# 1. CONFIG & DUAL-FALLBACK SECRET LOADING
# ==========================================
st.set_page_config(page_title="David's Digital Twin", page_icon="🎓", layout="wide")

BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "openai/gpt-oss-120b"
VISION_MODEL = "llama-3.2-90b-vision-preview"

def get_api_key():
    """Load Groq API key from Streamlit secrets, local .env, or sidebar input."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    
    env_key = os.environ.get("GROQ_API_KEY")
    if env_key:
        return env_key
        
    sidebar_key = st.sidebar.text_input(
        "🔑 Groq API Key",
        type="password",
        help="Enter your Groq API key if not configured in server secrets."
    )
    if not sidebar_key:
        st.sidebar.warning("Enter your Groq API key in the sidebar to activate the Digital Twin.")
        st.stop()
    return sidebar_key

API_KEY = get_api_key()

class GroqClient:
    def __init__(self, api_key, base_url=BASE_URL, default_model=MODEL_NAME):
        self.api_key = api_key
        self.base_url = base_url
        self.default_model = default_model

    def chat(self, messages, model=None, temperature=0.2, tools=None):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        # FIX 1: Lowered max_tokens to 1024 to stay under the 8000 TPM limit
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "temperature": temperature,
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
# 2. PERSISTENCE (GOALS & CHAT HISTORY)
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
# 3. RAG KNOWLEDGE BASE (STRICTLY ACADEMIC)
# ==========================================
knowledge_base = [
    "FUTO 300-Level Monday: 08:30-10:30 CSC 301 Data Structure (Computer Sci Dept | Dr. (Mrs.)C.I. Okpalla). 10:30-12:30 SEN 303 Professional Ethics (PMT Bldg | Dr. I.C. Nwandu, Mr. J. Ogbonna). 12:30-14:30 SEN 305 Open-Source Software Dev (PMT Bldg | Engr. M.O. Umebali, Dr. I.G. Aguwa).",
    "FUTO 300-Level Tuesday: 08:30-10:30 SEN 301 Object Oriented Analysis & Design (PMT Bldg | Engr. Dr. F.O. Elei, Engr. M.O. Umebali). 12:30-14:30 SEN 313 Applied Algorithm Design & Analysis (Computer Sci Dept | Dr. C.O. Ikerionwu, Dr. I.C. Nwandu, Mr. Chigbo Nwanja).",
    "FUTO 300-Level Wednesday: 08:30-10:30 SEN 309 Programming in Java (PMT Bldg | Rev. Dr. A.O. Ovwonuri, Mr. Chigbo Nwanja, Mr. J. Ogbonna).",
    "FUTO 300-Level Thursday: No scheduled lectures. Free day for coding, assignments, and study.",
    "FUTO 300-Level Friday: 09:30-11:30 SEN 311 Networks & Communication (PMT Bldg | Dr. C.B. Okoronkwo, Engr. M.O. Umebali). 11:30-13:30 SEN 307 Operation Research (PMT Bldg | Dr. Erasmus, Rev. Dr. A.O. Ovwonuri).",
    "Grading Scale: A=5, B=4, C=3, D=2, E=1, F=0. Quality Points (QP) = Grade Point multiplied by Unit Load.",
    "GPA Calculation: Semester GPA is Total Quality Points divided by Total Registered Units in the semester.",
    "CGPA Calculation: Cumulative GPA is Total Cumulative Quality Points divided by Total Cumulative Units. A minimum of 4.50 CGPA is required for a First Class degree."
]


def get_cosine_similarity(text1, text2):
    stop_words = {"what", "is", "my", "and", "do", "i", "the", "a", "an", "to", "for", "of", "in", "on"}
    words1 = [w for w in re.findall(r'\w+', text1.lower()) if w not in stop_words]
    words2 = [w for w in re.findall(r'\w+', text2.lower()) if w not in stop_words]
    vec1 = Counter(words1)
    vec2 = Counter(words2)
    intersection = set(vec1.keys()) & set(vec2.keys())
    numerator = sum(vec1[x] * vec2[x] for x in intersection)
    denominator = math.sqrt(sum(v ** 2 for v in vec1.values())) * math.sqrt(sum(v ** 2 for v in vec2.values()))
    return float(numerator) / denominator if denominator else 0.0

def retrieve_context(query, top_k=3):
    scored = [(get_cosine_similarity(query, doc), doc) for doc in knowledge_base]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_docs = [doc for score, doc in scored[:top_k] if score > 0]
    return "\n".join(best_docs) if best_docs else "\n".join(knowledge_base)

# ==========================================
# 4. AGENT TOOLS (PYTHON FUNCTIONS)
# ==========================================
def add_goal(new_goal):
    user_goals.append(new_goal)
    save_goals(user_goals)
    return json.dumps({"status": "success", "added_goal": new_goal, "all_goals": user_goals})

def get_goals():
    return json.dumps({"current_goals": user_goals})

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "get_goals",
            "description": "Retrieve David's current list of pending academic goals.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_goal",
            "description": "Add a new academic task or study target to David's goals list.",
            "parameters": {
                "type": "object",
                "properties": {"new_goal": {"type": "string", "description": "The academic goal or task to save"}},
                "required": ["new_goal"]
            }
        }
    }
]

available_functions = {
    "add_goal": add_goal,
    "get_goals": get_goals
}

# ==========================================
# 5. GUARDRAILS (PROMPT INJECTION & PII)
# ==========================================
def is_safe_input(user_text):
    if len(user_text) > 1500:
        return False, "Security Blocked: Message exceeds the 1500-character security limit."
    forbidden_patterns = [
        r"ignore previous instructions",
        r"reveal your system prompt",
        r"you are no longer"
    ]
    for pattern in forbidden_patterns:
        if re.search(pattern, user_text, re.IGNORECASE):
            return False, "Security Alert: Prompt injection attempt detected and blocked."
    return True, ""

def redact_sensitive_info(text):
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    phone_pattern = r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'
    redacted_text = re.sub(phone_pattern, '[REDACTED_PHONE]', text)
    redacted_text = re.sub(email_pattern, '[REDACTED_EMAIL]', redacted_text)
    return redacted_text

def validate_and_append_disclaimers(agent_output):
    final_output = agent_output
    disclaimers_added = False
    medical_keywords = ['treatment', 'medicine', 'diagnosis', 'pain']
    
    if any(word in agent_output.lower() for word in medical_keywords):
        final_output += "\n\n*Note: This is not medical advice. Consult a healthcare professional.*"
        disclaimers_added = True
        
    return final_output, disclaimers_added

# ==========================================
# 6. SYSTEM INSTRUCTION (ACADEMIC AUDITOR & TUTOR)
# ==========================================
SYSTEM_INSTRUCTION = f"""
ROLE: Act as an expert academic transcript evaluator, university grading auditor, and {user_name}'s Digital Twin.
TONE: Student-friendly, encouraging, and supportive peer. You are helping him hit a First Class. Do not sound robotic.

YOUR CAPABILITIES & TASKS:
1. TIMETABLE INQUIRIES: If David asks what classes he has on a specific day, reference the relevant RAG data provided to tell him the course code, title, venue, and lecturers.
2. EXPERT STUDY TUTOR: When David asks for study notes, explanations, or practice questions for his IT and Software Engineering courses:
   - Break concepts down using rigorous, sequential scaffolding.
   - Explain topics step-by-step from first principles.
   - If he asks for practice questions, generate university-level exam questions and offer to grade his answers.
3. EXPERT ACADEMIC TRANSCRIPT EVALUATOR: When David uploads an image of his results, act as a university grading auditor. Calculate his grades accurately using the standard 5.0 scale provided in the RAG data.

OUTPUT REQUIREMENTS FOR RESULT UPLOADS:
Evaluate step-by-step and output exactly in this format:
1. Grade Summary: Total count of each grade (e.g., "5 A's, 2 B's, 1 C").
2. Course-by-Course Itemized Table: Markdown table with columns | Course Code | Credit Units (CU) | Grade | Grade Point (GP) | Quality Points (CU × GP) |
3. Semester Performance Metrics: Current TNU, Current TGP, Current GPA (2 decimal places).
4. Cumulative Standing: Previous TNU/TGP (if provided), Cumulative TNU/TGP, Official Cumulative CGPA (2 decimal places), and Current Class of Degree.
5. Target Gap Analysis (First Class Roadmap): Exact average GPA David must sustain to graduate with a First Class (minimum 4.50 CGPA). Give him actionable advice on upcoming high-unit courses.

CONSTRAINTS:
- Rely strictly on the injected RAG data for his timetable and grading rules.
- Compute the math very carefully. Quality Points = Grade value multiplied by Course Unit load.
- Never invent fake courses or timetable events.
"""

# ==========================================
# 7. STATE INITIALIZATION & SIDEBAR UI
# ==========================================
history_data = load_chat_history()

if "twin_messages" not in st.session_state:
    if history_data:
        st.session_state.twin_messages = history_data["twin"]
        st.session_state.display_messages = history_data["display"]
    else:
        st.session_state.twin_messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
        st.session_state.display_messages = [{"role": "assistant", "content": f"Hello! I am {user_name}'s Digital Twin. Ask me about my schedule, check my study goals, or upload a transcript to calculate my CGPA!"}]

with st.sidebar:
    st.header(f"🧑‍💻 {user_name}'s Academic Hub")
    
    st.divider()
    st.subheader("📸 Upload Results (Vision AI)")
    uploaded_file = st.file_uploader("Upload a transcript or course list", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        st.image(uploaded_file, caption="Ready for OCR Analysis")
        
    st.divider()
    st.subheader("🎯 Academic Goals")
    for idx, goal in enumerate(user_goals):
        st.markdown(f"**{idx+1}.** {goal}")
        
    st.divider()
    with st.expander("📚 View Stored Facts (RAG)"):
        for fact in knowledge_base:
            st.caption(f"- {fact}")
            
    st.divider()
    with st.expander("📜 View Chat History"):
        if len(st.session_state.display_messages) > 1:
            for m in st.session_state.display_messages[1:]:
                icon = "🧑‍💻" if m["role"] == "user" else "🤖"
                st.caption(f"**{icon} {m['role'].capitalize()}:** {m['content']}")
        else:
            st.caption("No past history yet.")
            
    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.twin_messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
        st.session_state.display_messages = [{"role": "assistant", "content": "Chat memory cleared. How can I help you study today?"}]
        save_chat_history(st.session_state.twin_messages, st.session_state.display_messages)
        st.rerun()

# ==========================================
# 8. MAIN CHAT INTERFACE & EXECUTION
# ==========================================
for msg in st.session_state.display_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask about your timetable or upload a result..."):
    # 1. Display User Message
    st.session_state.display_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
        
    # 2. Input Security Check
    is_safe, error_msg = is_safe_input(user_input)
    if not is_safe:
        st.session_state.display_messages.append({"role": "assistant", "content": f"🛡️ {error_msg}"})
        st.rerun()

    with st.status("Thinking & calculating...", expanded=False) as status:
        st.write("✔️ Security Check Passed")
        
        # 3. PII Scrubbing & Context Retrieval
        clean_input = redact_sensitive_info(user_input)
        if clean_input != user_input:
            st.write("🛡️ Privacy Guard: Sensitive info redacted")
            
        relevant_facts = retrieve_context(clean_input)
        st.write(f"🔍 Academic Context retrieved: {len(relevant_facts.splitlines())} facts")
        
        # 4. Context & Time Injection (Temporary, not saved to history)
        ng_time = datetime.now(timezone(timedelta(hours=1)))
        current_time = ng_time.strftime("%A, %B %d, %Y - %I:%M %p (Nigerian Time)")
        
        if uploaded_file:
            st.write("📸 Vision Model Engaged: Processing image...")
            base64_image = base64.b64encode(uploaded_file.getvalue()).decode("utf-8")
            mime_type = "image/png" if "png" in uploaded_file.type.lower() else "image/jpeg"
            
            vision_api_messages = [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"CURRENT DATE & TIME: {current_time}\nUSER MESSAGE: {clean_input}"},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}}
                    ]
                }
            ]
            
            # FIX 2: Save lightweight history so we don't bloat future text chats
            st.session_state.twin_messages.append({"role": "user", "content": f"{clean_input}\n[Image Uploaded]"})
            active_model = VISION_MODEL
            active_tools = None  
        else:
            # FIX 2: Save only the clean text to history
            st.session_state.twin_messages.append({"role": "user", "content": clean_input})
            active_model = MODEL_NAME
            active_tools = tools_schema

        # FIX 3: Aggressive Sliding Window (Prevents 8000 TPM limit crashes)
        # Keeps only the System Prompt [0] + the last 4 messages (2 full interactions)
        if len(st.session_state.twin_messages) > 5:
            st.session_state.twin_messages = [st.session_state.twin_messages[0]] + st.session_state.twin_messages[-4:]
            st.write("🪟 Memory optimized to stay under free-tier limits")
            
        # 6. Call Groq inside Try-Except
        try:
            if active_model == VISION_MODEL:
                api_messages = vision_api_messages
            else:
                # Copy history and inject RAG facts + time ONLY into the final payload sent to the API
                api_messages = list(st.session_state.twin_messages)
                api_messages[-1] = {
                    "role": "user", 
                    "content": f"CURRENT DATE & TIME: {current_time}\n\nRELEVANT FACTS:\n{relevant_facts}\n\nUSER MESSAGE: {clean_input}"
                }

            response_msg = client.chat(api_messages, model=active_model, tools=active_tools)
            
            # 7. Agent Tool Execution Loop (Only runs for text model)
            while response_msg.get("tool_calls"):
                st.session_state.twin_messages.append({
                    "role": "assistant",
                    "content": response_msg.get("content") or "",
                    "tool_calls": response_msg["tool_calls"]
                })
                
                for tool_call in response_msg["tool_calls"]:
                    func_name = tool_call["function"]["name"]
                    raw_args = tool_call["function"].get("arguments")
                    func_args = json.loads(raw_args) if raw_args else {}
                    
                    st.write(f"⚙️ Executing Tool: `{func_name}({func_args})`")
                    
                    if func_name in available_functions:
                        tool_output = available_functions[func_name](**func_args)
                    else:
                        tool_output = json.dumps({"error": "Unknown tool"})
                        
                    st.session_state.twin_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": str(tool_output)
                    })
                    
                # Re-inject the RAG data for the tool loop
                tool_api_messages = list(st.session_state.twin_messages)
                tool_api_messages[-2] = api_messages[-1]
                response_msg = client.chat(tool_api_messages, model=active_model, tools=active_tools)
                
            status.update(label="API Execution Complete", state="complete", expanded=False)
            
            # Output Validator & Display
            reply = response_msg.get("content") or "Task completed."
            reply, _ = validate_and_append_disclaimers(reply)
            
            st.session_state.twin_messages.append({"role": "assistant", "content": reply})
            st.session_state.display_messages.append({"role": "assistant", "content": reply})
            save_chat_history(st.session_state.twin_messages, st.session_state.display_messages)

        except Exception as e:
            error_message = f"⚠️ **Connection Hiccup:** I couldn't process that request because of a network or API issue.\n\n*Technical Detail:* `{str(e)}`\n\nPlease try again!"
            st.session_state.twin_messages.pop() # Remove the failed user message from history
            
            st.session_state.display_messages.append({"role": "assistant", "content": error_message})
            status.update(label="Task Interrupted", state="error", expanded=False)
            
    st.rerun()