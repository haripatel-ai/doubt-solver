import json
import time
import uuid
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"  # change if Google renames/retires it
HISTORY_FILE = Path("chat_history.json")

BASE = (
    "You are a patient tutor helping students solve doubts. "
    "Explain step by step in simple language with a small example, "
    "and check at the end whether the explanation made sense. "
)

# To add a subject, just add one more line here.
SUBJECTS = {
    "💬 General": BASE,
    "🧮 Maths": BASE + "Show full working for every calculation and double-check the final answer.",
    "⚛️ Physics": BASE + "State the formula used, define each symbol, and include units in every step.",
    "🧪 Chemistry": BASE + "Balance every equation, name compounds clearly, and explain the reasoning behind reactions.",
    "🧬 Biology": BASE + "Use simple diagrams in text form, memory tricks, and real-life examples.",
    "💻 Coding / Data Structures": BASE + "Use short code examples, explain time complexity, and mention common mistakes.",
    "📜 History & Civics": BASE + "Give dates, causes and effects, and a short summary at the end.",
    "📈 Economics & Commerce": BASE + "Define key terms first and use simple real-world examples.",
    "✍️ English & Writing": BASE + "Explain grammar rules with examples and suggest improvements to the student's writing.",
}

st.set_page_config(page_title="Doubt Solver", page_icon="🎓", layout="centered")


@st.cache_resource
def get_client():
    return genai.Client()  # reads GEMINI_API_KEY from the environment


client = get_client()


# ---------- Saving and loading chats ----------
def load_chats():
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_chats():
    HISTORY_FILE.write_text(
        json.dumps(st.session_state.chats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def new_chat(subject):
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {
        "title": "New chat",
        "subject": subject,
        "created": time.time(),
        "messages": [],
    }
    st.session_state.current = cid
    save_chats()


if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
    st.session_state.current = None

# ---------- Sidebar ----------
with st.sidebar:
    st.title("🎓 Doubt Solver")
    subject = st.selectbox("Subject for a new chat", list(SUBJECTS))
    if st.button("➕ New chat", use_container_width=True):
        new_chat(subject)
        st.rerun()

    image = st.file_uploader(
        "Attach a photo of the problem (optional)", type=["png", "jpg", "jpeg"]
    )
    st.caption("Remove the photo with the X after it has been answered.")

    st.divider()
    st.subheader("History")
    if not st.session_state.chats:
        st.caption("No chats yet.")

    ordered = sorted(
        st.session_state.chats.items(), key=lambda kv: kv[1]["created"], reverse=True
    )
    for cid, c in ordered:
        col1, col2 = st.columns([5, 1])
        is_current = cid == st.session_state.current
        if col1.button(
            c["title"],
            key=f"open_{cid}",
            use_container_width=True,
            type="primary" if is_current else "secondary",
        ):
            st.session_state.current = cid
            st.rerun()
        if col2.button("🗑️", key=f"del_{cid}"):
            del st.session_state.chats[cid]
            if st.session_state.current == cid:
                st.session_state.current = None
            save_chats()
            st.rerun()

# ---------- Main area ----------
cid = st.session_state.current
chat = st.session_state.chats.get(cid) if cid else None

st.header("Ask your doubt")
if chat:
    st.caption(f"Subject: {chat['subject']}")
else:
    st.caption(f"New chat will use: {subject}")
    st.info("Type a question below to get started. Try: *Explain stack vs queue*")

if chat:
    for m in chat["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

prompt = st.chat_input("Type your doubt here...")

if prompt:
    if not chat:
        new_chat(subject)
        cid = st.session_state.current
        chat = st.session_state.chats[cid]

    if not chat["messages"]:
        chat["title"] = prompt[:35] + ("…" if len(prompt) > 35 else "")

    # Rebuild the model's memory from the saved messages
    history = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in chat["messages"]
    ]
    system = SUBJECTS.get(chat["subject"], BASE)

    with st.chat_message("user"):
        st.markdown(prompt)
        if image:
            st.image(image, width=250)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                gchat = client.chats.create(
                    model=MODEL,
                    config=types.GenerateContentConfig(system_instruction=system),
                    history=history,
                )
                parts = [prompt]
                if image:
                    parts.insert(
                        0,
                        types.Part.from_bytes(data=image.getvalue(), mime_type=image.type),
                    )
                reply = gchat.send_message(parts).text
            except Exception as e:
                reply = None
                st.error(f"Sorry, something went wrong: {e}")
        if reply:
            st.markdown(reply)

    if reply:
        saved_prompt = prompt + ("\n\n*(photo attached)*" if image else "")
        chat["messages"].append({"role": "user", "content": saved_prompt})
        chat["messages"].append({"role": "assistant", "content": reply})
        save_chats()
        st.rerun()
