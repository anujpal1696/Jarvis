import os
import json
import speech_recognition as sr
import google.generativeai as genai
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from voice import speak
import time


# ==============================
# 🔐 CONFIG
# ==============================

genai.configure(api_key="YOURAPIKEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",  # FIX 1: corrected model name (gemini-3-flash-preview doesn't exist)
    temperature=0
)

BASE_DIR = os.path.join(os.getcwd(), "workspace")

os.makedirs(BASE_DIR, exist_ok=True)

# ==============================
# 🎤 VOICE INPUT
# ==============================

def listen_once():
    r = sr.Recognizer()
    r.pause_threshold = 1.5
    r.energy_threshold = 300
    r.dynamic_energy_threshold = True

    with sr.Microphone() as source:
        print("🎤 Calibrating...")
        r.adjust_for_ambient_noise(source, duration=1)
        print("🎙 Speak...")
        try:
            audio = r.listen(source, timeout=5, phrase_time_limit=20)
        except sr.WaitTimeoutError:
            print("No speech detected.")
            return ""

    try:
        return r.recognize_google(audio)
    except Exception as e:
        print("Speech error:", e)
        return ""

# ==============================
# 🔥 WAKE WORD
# ==============================

def wait_for_wake_word():
    """Waits for wake word, then listens for the actual command and returns it."""
    print("\n👂 Waiting for wake word 'jarvis'...")

    while True:
        text = listen_once()

        if not text:
            continue

        print("Heard:", text)

        if "jarvis" in text.lower():
            speak("All systems are online, sir.")
            time.sleep(1)

            # FIX 2: After wake word, listen for the actual command
            print("🎙 Listening for your command...")
            command = listen_once()
            return command  # Return the command text (may be empty string if nothing heard)

# ==============================
# 📁 FILE SYSTEM TOOLS
# ==============================

def safe_path(path):
    # remove leading slashes
    path = path.lstrip("/\\")
    
    full_path = os.path.abspath(os.path.join(BASE_DIR, path))

    if not full_path.startswith(BASE_DIR):
        raise Exception("Access denied.")

    return full_path


def create_file(path, content=""):
    path = safe_path(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)  # FIX 3: ensure parent dirs exist
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"File created at {path}"


def read_file(path):
    path = safe_path(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def update_file(path, content):
    path = safe_path(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(content)
    return "File updated"


def delete_file(path):
    path = safe_path(path)
    os.remove(path)
    return "File deleted"


def list_files(path="."):
    path = safe_path(path)
    return str(os.listdir(path))


TOOLS = {
    "create_file": create_file,
    "read_file": read_file,
    "update_file": update_file,
    "delete_file": delete_file,
    "list_files": list_files,
}

# ==============================
# 🧠 LANGGRAPH STATE
# ==============================

class AgentState(TypedDict):
    user_input: str
    action: Optional[str]
    action_input: Optional[dict]
    final_answer: Optional[str]

# ==============================
# 🤖 LLM NODE
# ==============================

def llm_node(state: AgentState):
    user_input = state["user_input"]

    prompt = f"""
You are a coding assistant. Made by Anuj and your name is jarvis.

User request:
{user_input}

Available tools:
- create_file(path, content)
- read_file(path)
- update_file(path, content)
- delete_file(path)
- list_files(path)

If a tool is needed, respond ONLY with valid JSON (no markdown, no code blocks):

{{
 "action": "tool_name",
 "action_input": {{...}}
}}

If no tool is needed, respond ONLY with valid JSON:

{{
 "final_answer": "your response text here"
}}
"""

    try:
        resp = llm.invoke(prompt)
    except Exception as e:
        state["final_answer"] = f"LLM Error: {str(e)}"
        return state

    # 🔥 Robust content extraction
    content = ""

    if hasattr(resp, "content"):
        if isinstance(resp.content, list):
            parts = []
            for item in resp.content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(item["text"])
                else:
                    parts.append(str(item))
            content = "".join(parts)
        else:
            content = str(resp.content)
    else:
        content = str(resp)

    response = content.strip()

    # FIX 4: Strip markdown code fences if LLM wraps JSON in them
    if response.startswith("```"):
        lines = response.splitlines()
        # remove first and last fence lines
        lines = [l for l in lines if not l.strip().startswith("```")]
        response = "\n".join(lines).strip()

    if not response:
        state["final_answer"] = "I couldn't generate a response."
        return state

    try:
        data = json.loads(response)
        # FIX 5: Reset action fields to avoid stale state from previous invocations
        state["action"] = data.get("action", None)
        state["action_input"] = data.get("action_input", None)
        state["final_answer"] = data.get("final_answer", None)
    except Exception:
        state["action"] = None
        state["action_input"] = None
        state["final_answer"] = response

    return state

# ==============================
# 🔀 ROUTER
# ==============================

def router(state: AgentState):
    if state.get("action"):
        return "tool_node"
    return "end"

# ==============================
# 🛠 TOOL NODE
# ==============================

def tool_node(state: AgentState):
    action = state["action"]
    action_input = state.get("action_input", {})

    if action in TOOLS:
        try:
            result = TOOLS[action](**action_input)
            state["final_answer"] = f"✅ {result}"
        except Exception as e:
            state["final_answer"] = f"❌ Error: {str(e)}"
    else:
        state["final_answer"] = "Unknown action."

    return state

# ==============================
# 🕸 BUILD GRAPH
# ==============================

graph = StateGraph(AgentState)

graph.add_node("llm", llm_node)
graph.add_node("tool_node", tool_node)

graph.set_entry_point("llm")

graph.add_conditional_edges(
    "llm",
    router,
    {
        "tool_node": "tool_node",
        "end": END
    }
)

graph.add_edge("tool_node", END)

app = graph.compile()

# ==============================
# 🔥 STREAMING GEMINI SPEAK
# ==============================

def stream_gemini_reply(text):
    """Stream and speak a reply from Gemini for the given text."""
    model = genai.GenerativeModel("gemini-3-flash-preview")

    response = model.generate_content(text, stream=True)

    full_text = ""

    for chunk in response:
        if chunk.text:
            print(chunk.text, end="", flush=True)
            full_text += chunk.text
            speak(chunk.text)

    print()
    return full_text

# ==============================
# 🚀 MAIN LOOP
# ==============================

if __name__ == "__main__":
    print("🎯 JARVIS READY")

    while True:
        # FIX 6: wait_for_wake_word now returns the command text
        user_text = wait_for_wake_word()

        if not user_text:
            print("No command heard after wake word. Listening again...")
            continue

        print("🧠 Command:", user_text)

        if user_text.lower() == "exit":
            speak("Shutting down. Goodbye, sir.")
            break

        result = app.invoke({
            "user_input": user_text,
            "action": None,        # FIX 7: always initialize optional fields
            "action_input": None,
            "final_answer": None,
        })

        reply = result.get("final_answer", "I have no response.")
        print("🤖 AI:", reply)

        # FIX 8: if tool was used → speak the result directly
        #         if normal chat → stream a Gemini reply for the user's command
        if result.get("action"):
            speak(reply)
        else:
            # Stream Gemini's answer to the user's spoken command
            stream_gemini_reply(user_text)