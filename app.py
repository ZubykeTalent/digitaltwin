import os
import json
import hmac
import re
import base64
import psycopg2
from datetime import datetime, timezone, timedelta
import requests
import streamlit as st

# ==========================================
# 1. CONFIG & SECRETS
# ==========================================
st.set_page_config(page_title="David's Digital Twin", page_icon="🎓", layout="wide")

# ==========================================
# 0. PERSONAL ACCESS GATE (PASSWORD SECURITY)
# ==========================================
def get_app_password():
    try:
        if "APP_PASSWORD" in st.secrets:
            return str(st.secrets["APP_PASSWORD"])
    except Exception:
        pass
    env_pw = os.environ.get("APP_PASSWORD")
    return str(env_pw) if env_pw else None

def require_login():
    if st.session_state.get("authenticated", False):
        return

    expected_password = get_app_password()
    if not expected_password:
        st.error("Security Lock: APP_PASSWORD is not configured in Secrets.")
        st.stop()

    st.title("🔒 Private Digital Twin")
    st.caption("Authorized personal access only.")

    with st.form("login_form", clear_on_submit=True):
        entered_password = st.text_input("Enter Password", type="password")
        submitted = st.form_submit_button("Unlock", type="primary")

    if submitted:
        if hmac.compare_digest(str(entered_password), expected_password):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password. Access denied.")

    st.stop()

require_login()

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
            "max_tokens": 800 if active_image else 1000,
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

def get_db_connection():
    return psycopg2.connect(st.secrets["DATABASE_URL"])

def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS app_memory (
            key VARCHAR(50) PRIMARY KEY,
            data TEXT
        )
    ''')
    conn.commit()
    cur.close()
    conn.close()

def save_to_db(key, data):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute('''
            INSERT INTO app_memory (key, data) VALUES (%s, %s)
            ON CONFLICT (key) DO UPDATE SET data = EXCLUDED.data
        ''', (key, json.dumps(data)))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        st.error(f"Database Save Error: {e}")

def load_from_db(key, default_value):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT data FROM app_memory WHERE key = %s", (key,))
        row = cur.fetchone()
        cur.close()
        conn.close()
        if row:
            return json.loads(row[0])
    except Exception:
        pass
    return default_value

# Auto-initialize tables when the app wakes up
init_db()

# ==========================================
# 3. TOOLS & MEMORY
# ==========================================
def save_chat_history(twin_msgs, display_msgs):
    save_to_db("chat_history", {"twin": twin_msgs, "display": display_msgs})

# Load goals securely from the database
user_goals = load_from_db("user_goals", [
    "Maintain a minimum of 4.50 CGPA for First Class", 
    "Prepare for upcoming FUTO 300-level continuous assessments"
])

def add_goal(new_goal):
    user_goals.append(new_goal)
    save_to_db("user_goals", user_goals)
    return json.dumps({"status": "success", "added_goal": new_goal})

def get_goals():
    return json.dumps({"current_goals": user_goals})

def calculate_transcript_math(courses_data, previous_tnu=0, previous_tgp=0):
    try:
        courses = json.loads(courses_data)
        grade_scale = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1, "F": 0}
        tnu, tgp = 0, 0
        counts = {"A":0, "B":0, "C":0, "D":0, "E":0, "F":0}
        table = ["| Course Code | Credit Units (CU) | Grade | Grade Point (GP) | Quality Points (CU × GP) |", "|---|---|---|---|---|"]
        
        for c in courses:
            code, unit, grade = str(c.get("code", "UNK")), int(c.get("units", 0)), str(c.get("grade", "F")).upper()
            gp = grade_scale.get(grade, 0)
            qp = unit * gp
            tnu += unit
            tgp += qp
            if grade in counts: counts[grade] += 1
            table.append(f"| {code} | {unit} | {grade} | {gp} | {qp} |")
            
        gpa = tgp / tnu if tnu > 0 else 0.0
        cum_tnu, cum_tgp = tnu + int(previous_tnu), tgp + int(previous_tgp)
        cgpa = cum_tgp / cum_tnu if cum_tnu > 0 else 0.0
        
        summary_str = ", ".join([f"{v} {k}'s" for k, v in counts.items() if v > 0])
        
        output = f"### 1. Grade Summary\n{summary_str}\n\n### 2. Course-by-Course Itemized Table\n" + "\n".join(table) + "\n\n"
        output += f"### 3. Semester Performance Metrics\n- Current TNU: **{tnu}**\n- Current TGP: **{tgp}**\n- Current GPA: **{gpa:.2f}**\n\n"
        
        if previous_tnu > 0:
            class_deg = "First Class" if cgpa >= 4.50 else "Second Class Upper" if cgpa >= 3.50 else "Second Class Lower" if cgpa >= 2.40 else "Third Class"
            output += f"### 4. Cumulative Standing\n- Previous TNU/TGP: {previous_tnu} / {previous_tgp}\n- Cumulative TNU/TGP: {cum_tnu} / {cum_tgp}\n- Official CGPA: **{cgpa:.2f}**\n- Current Class of Degree: **{class_deg}**\n\n"
            
        output += f"### 5. Target Gap Analysis (First Class Roadmap)\n"
        current_target = cgpa if previous_tnu > 0 else gpa
        if current_target >= 4.50:
            output += f"You are currently at **{current_target:.2f}**, maintaining a First Class! Keep averaging 4.50+ to hold this position."
        else:
            output += f"You are currently at **{current_target:.2f}**. To reach the 4.50 First Class threshold, you must strictly target A's in upcoming high-unit courses to pull your average up."
        
        return json.dumps({"status": "success", "calculated_report": output})
    except Exception as e:
        return json.dumps({"error": f"Failed to calculate. Ensure courses_data is valid JSON array. Details: {str(e)}"})

tools_schema = [
    {"type": "function", "function": {"name": "get_goals", "description": "Retrieve pending goals.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "add_goal", "description": "Add a new goal.", "parameters": {"type": "object", "properties": {"new_goal": {"type": "string"}}, "required": ["new_goal"]}}},
    {"type": "function", "function": {"name": "calculate_transcript_math", "description": "Calculates 100% accurate GPA/CGPA. Pass extracted course codes, units, and grades here instead of doing math yourself.", "parameters": {"type": "object", "properties": {"courses_data": {"type": "string", "description": "JSON string array of objects with keys: 'code' (string), 'units' (int), 'grade' (string A-F). Example: '[{\"code\": \"MTH 201\", \"units\": 3, \"grade\": \"A\"}]'"}, "previous_tnu": {"type": "integer", "description": "Total units from previous semesters (optional, default 0)"}, "previous_tgp": {"type": "integer", "description": "Total grade points from previous semesters (optional, default 0)"}}, "required": ["courses_data"]}}}
]

available_functions = {"add_goal": add_goal, "get_goals": get_goals, "calculate_transcript_math": calculate_transcript_math}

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
- MONDAY: 08:30-10:30 CSC 301 Data Structure, 3 Units (Computer Sci Dept | Dr. (Mrs.)C.I. Okpalla). 10:30-12:30 SEN 303 Professional Ethics in Software Engineering, 2 Units (PMT Bldg | Dr. I.C. Nwandu, Mr. J. Ogbonna). 12:30-14:30 SEN 305 Open-Source Software Dev & Practice, 2 Units (PMT Bldg | Engr. M.O. Umebali, Dr. I.G. Aguwa).
- TUESDAY: 08:30-10:30 SEN 301 Object Oriented Analysis & Design, 2 Units (PMT Bldg | Engr. Dr. F.O. Elei, Engr. M.O. Umebali). 10:30-12:30 SEN 307 Operation Research, 3 Units (PMT Bldg | Dr. Erasmus, Rev. Dr. A.O. Ovwonuri). 12:30-14:30 SEN 313 Applied Algorithm Design & Analysis, 3 Units (Computer Sci Dept | Dr. C.O. Ikerionwu, Dr. I.C. Nwandu, Mr. Chigbo Nwanja).
- WEDNESDAY:10:30-12:30 SEN 307 Operation Research, 3 Units (PMT Bldg | Dr. Erasmus, Rev. Dr. A.O. Ovwonuri). 12:30-13:30 HUM 301 Fundamentals in Science, Technology & Human Society, 1 Unit(SMAT Bldg | Sir Prof.). 13:30-15:30 SEN 311 Networks & Communication, 3 Units (PMT Bldg | Dr. C.B. Okoronkwo, Engr. M.O. Umebali).
- THURSDAY:10:30-12:30 SEN 309 Programming in Java, 3 Units (PMT Bldg | Rev. Dr. A.O. Ovwonuri, Mr. Chigbo Nwanja, Mr. J. Ogbonna).
- FRIDAY: PRACTICALS.

YOUR CAPABILITIES & TASKS:
1. TIMETABLE INQUIRIES: Use the exact timetable above to answer questions about classes based on the CURRENT CLOCK provided at the top of this prompt.
2. EXPERT STUDY TUTOR: Break concepts down using rigorous scaffolding and first principles. Generate practice questions if asked.
3. EXPERT ACADEMIC TRANSCRIPT EVALUATOR: When David uploads results, DO NOT attempt to do the math yourself. You must strictly extract the courses, units, and letter grades from the image and immediately pass them to the 'calculate_transcript_math' tool. Return exactly what the tool outputs.
"""

# ==========================================
# 6. UI & EXECUTION
# ==========================================
# Load chat history from the PostgreSQL server
if "twin_messages" not in st.session_state:
    db_history = load_from_db("chat_history", None)
    
    if db_history:
        st.session_state.twin_messages = db_history["twin"]
        st.session_state.display_messages = db_history["display"]
    else:
        st.session_state.twin_messages = [{"role": "system", "content": BASE_SYSTEM_INSTRUCTION}]
        st.session_state.display_messages = [{"role": "assistant", "content": "Chat memory cleared. How can I help you study today?"}]

with st.sidebar:
    st.header(f"🧑‍💻 {user_name}'s Academic Hub")
    st.divider()
    st.subheader("📸 Analyze Results")
    
    # 1. Create a permanent memory vault for the camera and image
    if "camera_active" not in st.session_state:
        st.session_state.camera_active = False
    if "captured_image" not in st.session_state:
        st.session_state.captured_image = None

    # 2. Show the open button OR the live camera
    if not st.session_state.camera_active:
        if st.button("📷 Tap to Open Camera", use_container_width=True):
            st.session_state.camera_active = True
            st.session_state.captured_image = None # Reset old photos
            st.rerun()
    else:
        photo = st.camera_input("Take your picture")
        if photo:
            # Save the photo and instantly shut down the camera UI
            st.session_state.captured_image = photo
            st.session_state.camera_active = False
            st.rerun()
        if st.button("❌ Cancel Camera", use_container_width=True):
            st.session_state.camera_active = False
            st.rerun()
            
    # 3. Keep the gallery option as a backup
    uploaded_file = st.file_uploader("Or choose from gallery 📁", type=["jpg", "jpeg", "png"])
    
    # 4. Use whichever photo was provided (Gallery takes priority if both exist)
    active_image = uploaded_file or st.session_state.captured_image
    
if active_image:
        st.image(active_image, caption="Ready for OCR Analysis")
        
        if st.button("🚀 Auto-Calculate Transcript", type="primary", use_container_width=True):
            with st.spinner("Analyzing transcript... please wait 15 seconds."):
                import base64
                import requests
                
                active_image.seek(0)
                encoded_string = base64.b64encode(active_image.read()).decode("utf-8")
                
                st.session_state.display_messages.append({"role": "user", "content": "Uploaded a transcript for analysis."})
                
                # 1. FORCE THE AI TO ONLY SPEAK IN JSON COMPUTER CODE
                vision_payload = {
                    "model": "qwen/qwen3.8-27b",
                    "messages": [
                        {"role": "system", "content": 'You are a data extractor. You MUST output ONLY a valid JSON array of objects with keys "code" (string), "units" (integer), and "grade" (string). DO NOT add any conversational text, markdown wrapping, or backticks. Example: [{"code":"MTH 201","units":2,"grade":"A"}]'},
                        {"role": "user", "content": [
                            {"type": "text", "text": "Extract the course data from this image into pure JSON."},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded_string}"}}
                        ]}
                    ],
                    "max_tokens": 1000,
                    "temperature": 0.1
                }
                
                try:
                    headers = {"Authorization": f"Bearer {get_api_key()}", "Content-Type": "application/json"}
                    response = requests.post(BASE_URL, headers=headers, json=vision_payload)
                    result_text = response.json()["choices"][0]["message"]["content"].strip()
                    
                    if result_text.startswith("```json"):
                        result_text = result_text.replace("```json", "").replace("```", "").strip()
                    elif result_text.startswith("```"):
                        result_text = result_text.replace("```", "").strip()
                        
                    raw_calc = calculate_transcript_math(result_text)
                    
                    # 1. EXTRACT THE BEAUTIFUL MARKDOWN TABLE FROM THE RAW JSON DATA
                    import json
                    try:
                        calc_data = json.loads(raw_calc)
                        final_calculation = calc_data.get("calculated_report", raw_calc)
                    except Exception:
                        final_calculation = raw_calc
                    
                    st.session_state.display_messages.append({"role": "assistant", "content": final_calculation})
                    save_chat_history(st.session_state.twin_messages, st.session_state.display_messages)
                    
                    if 'captured_image' in st.session_state:
                        st.session_state.captured_image = None
                    
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Failed to process. Details: {e}")

        if st.session_state.captured_image and st.button("🗑️ Remove Camera Photo", use_container_width=True):
            st.session_state.captured_image = None
            st.rerun()

# 2. FORCE EVERYTHING BELOW THIS LINE BACK INTO THE LEFT SIDEBAR
with st.sidebar:
    st.divider()
    st.subheader("🎯 Academic Goals")
    for idx, goal in enumerate(user_goals): 
        st.markdown(f"**{idx+1}.** {goal}")
    st.divider()
    
    with st.expander("📄 View Chat History"):
        if len(st.session_state.display_messages) > 1:
            for m in st.session_state.display_messages[1:]:
                st.caption(f"**{ '🧑‍💻' if m['role'] == 'user' else '🤖' } {m['role'].capitalize()}:** {m['content']}")
        else:
            st.caption("No past history yet.")
            
    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.twin_messages = [{"role": "system", "content": BASE_SYSTEM_INSTRUCTION}]
        st.session_state.display_messages = [{"role": "assistant", "content": "Chat memory cleared. How can I help you study today?"}]
        st.session_state.captured_image = None
        save_chat_history(st.session_state.twin_messages, st.session_state.display_messages)
        st.rerun()

    if st.button("🔒 Lock / Sign Out", use_container_width=True):
        st.session_state["authenticated"] = False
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
        
        if active_image:
            base64_image = base64.b64encode(active_image.getvalue()).decode("utf-8")
            mime_type = "image/png" if "png" in active_image.type.lower() else "image/jpeg"
            
            vision_api_messages = [
               {"role": "system", "content": "You are an Expert Transcript Evaluator. Strictly extract course codes, units, and grades from the image and pass them to the 'calculate_transcript_math' tool. DO NOT do the math yourself."},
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
            active_tools = tools_schema 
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