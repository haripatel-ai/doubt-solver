import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"  # change if Google renames/retires it

BASE = (
    "You are a patient tutor helping students solve doubts. "
    "Explain step by step in simple language with a small example, "
    "and check at the end whether the explanation made sense. "
)

SUBJECTS = {
    "General": BASE,
    "Maths": BASE + "Show full working for every calculation and double-check the final answer.",
    "Physics": BASE + "State the formula used, define each symbol, and include units in every step.",
    "Coding / Data Structures": BASE + "Use short code examples, explain time complexity, and mention common mistakes.",
}

st.set_page_config(page_title="Doubt Solver", page_icon="🎓", layout="centered")


@st.cache_resource
def get_client():
    return genai.Client()  # reads GEMINI_API_KEY from the environment


client = get_client()

# ---------- Sidebar ----------
with st.sidebar:
    st.title("🎓 Doubt Solver")
    subject = st.selectbox("Subject", list(SUBJECTS))
    image = st.file_uploader(
        "Attach a photo of the problem (optional)", type=["png", "jpg", "jpeg"]
    )
    st.caption("Remove the photo with the X after it has been answered.")
    if st.button("🗑️ New chat", use_container_width=True):
        st.session_state.subject = None  # forces a reset below
        st.rerun()

# ---------- (Re)start the chat when subject changes ----------
if st.session_state.get("subject") != subject:
    st.session_state.subject = subject
    st.session_state.messages = []
    st.session_state.chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(system_instruction=SUBJECTS[subject]),
    )

# ---------- Main area ----------
st.header("Ask your doubt")
st.caption(f"Mode: {subject}")

if not st.session_state.messages:
    st.info("Type a question below to get started. Try: *Explain stack vs queue*")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Type your doubt here...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        if image:
            st.image(image, width=250)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                parts = [prompt]
                if image:
                    parts.insert(
                        0,
                        types.Part.from_bytes(data=image.getvalue(), mime_type=image.type),
                    )
                reply = st.session_state.chat.send_message(parts).text
            except Exception as e:
                reply = f"Sorry, something went wrong: {e}"
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
