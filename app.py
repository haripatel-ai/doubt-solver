import json
import os
import time
import uuid
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"  # change if Google renames/retires it
HISTORY_FILE = Path("chat_history.json")
NOTES_DIR = Path("notes")
NOTES_DIR.mkdir(exist_ok=True)
MAX_NOTES_CHARS = 300_000  # safety limit on how much note text is sent

AVATARS = {"user": "🧑‍🎓", "assistant": "🎓"}

BASE = (
    "You are a patient tutor helping students solve doubts. "
    "Explain step by step in simple language with a small example, "
    "and check at the end whether the explanation made sense. "
)


def subject(extra, starters):
    return {"prompt": BASE + extra, "starters": starters}


# To add a subject, add one more entry here. It appears automatically as a card.
SUBJECTS = {
    "💬 General": subject(
        "",
        ["How does the internet work?", "Make me a simple study plan for exams", "Weather vs climate?"],
    ),
    "🧮 Maths": subject(
        "Show full working for every calculation and double-check the final answer.",
        ["Explain the Pythagoras theorem", "How do I solve quadratic equations?", "Permutation vs combination?"],
    ),
    "⚛️ Physics": subject(
        "State the formula used, define each symbol, and include units in every step.",
        ["Explain Newton's three laws", "Why is the sky blue?", "Speed vs velocity?"],
    ),
    "🧪 Chemistry": subject(
        "Balance every equation, name compounds clearly, and explain the reasoning behind reactions.",
        ["How do I balance equations?", "Ionic vs covalent bonds?", "Explain periodic table trends"],
    ),
    "🧬 Biology": subject(
        "Use simple diagrams in text form, memory tricks, and real-life examples.",
        ["Explain photosynthesis step by step", "Mitosis vs meiosis?", "How does DNA replicate?"],
    ),
    "💻 Coding / Data Structures": subject(
        "Use short code examples, explain time complexity, and mention common mistakes.",
        ["Explain stack vs queue", "What is Big O notation?", "How does a linked list work?"],
    ),
    "📜 History & Civics": subject(
        "Give dates, causes and effects, and a short summary at the end.",
        ["Causes of World War I", "How does a bill become law in India?", "What was the Industrial Revolution?"],
    ),
    "📈 Economics & Commerce": subject(
        "Define key terms first and use simple real-world examples.",
        ["What is inflation?", "Explain demand and supply", "GDP vs GNP?"],
    ),
    "✍️ English & Writing": subject(
        "Explain grammar rules with examples and suggest improvements to the student's writing.",
        ["Active vs passive voice", "How do I write a strong essay intro?", "Who vs whom?"],
    ),
}

FOLLOWUPS = {
    "💡 Simpler": "Explain that again in simpler words.",
    "📝 Example": "Give me one more example.",
    "❓ Quiz me": "Ask me 3 short questions to test my understanding of this, one at a time.",
    "📋 Summary": "Summarize this in 4-5 short bullet points.",
}

st.set_page_config(
    page_title="Doubt Solver", page_icon="🎓", layout="wide", initial_sidebar_state="expanded"
)

# ---------- Look and feel ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
  background:
    radial-gradient(1100px 600px at 8% -10%, rgba(124,92,255,.28), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(14,165,180,.22), transparent 60%),
    #0f1020;
}
[data-testid="stSidebar"] {
  background: rgba(23,25,53,.78);
  backdrop-filter: blur(14px);
  border-right: 1px solid rgba(255,255,255,.07);
}
.block-container { max-width: 980px; padding-top: 2rem; }

.hero-title {
  font-size: 2.8rem; font-weight: 800; line-height: 1.15; margin: .2rem 0 .4rem;
  background: linear-gradient(90deg,#9b8cff,#4fd1c5,#ff8ad8,#9b8cff);
  background-size: 250% auto;
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  animation: shift 9s linear infinite;
}
.hero-sub { color: #aab0d6; font-size: 1.05rem; margin-bottom: 1.4rem; }
.section-label { color:#8f95c4; font-size:.8rem; letter-spacing:.12em; text-transform:uppercase; margin: 1.2rem 0 .4rem; }
@keyframes shift { to { background-position: 250% center; } }

[data-testid="stChatMessage"] {
  background: rgba(255,255,255,.04);
  border: 1px solid rgba(255,255,255,.07);
  border-radius: 18px; padding: 14px 18px; margin-bottom: 12px;
  animation: fadeUp .45s ease both;
}
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }

.stButton > button {
  border-radius: 14px; border: 1px solid rgba(255,255,255,.12);
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}
.stButton > button:hover {
  transform: translateY(-3px);
  box-shadow: 0 10px 26px rgba(124,92,255,.35);
  border-color: #7c5cff;
}
.stButton > button:active { transform: translateY(0) scale(.98); }
[data-testid="stChatInput"] { border-radius: 18px; }
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: #3a3d6b; border-radius: 8px; }
</style>
""",
    unsafe_allow_html=True,
)


def get_setting(name):
    """Read a setting from Streamlit secrets (online) or environment variables (your PC)."""
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


# On a public website, set PUBLIC_MODE = "1" in Secrets so visitors never see each other's chats.
PUBLIC_MODE = str(get_setting("PUBLIC_MODE") or "").lower() in ("1", "true", "yes")


@st.cache_resource
def get_client():
    return genai.Client(api_key=get_setting("GEMINI_API_KEY"))


client = get_client()


# ---------- Saving and loading chats ----------
def load_chats():
    if PUBLIC_MODE:
        return {}
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_chats():
    if PUBLIC_MODE:
        return  # chats stay only in this visitor's browser session
    HISTORY_FILE.write_text(
        json.dumps(st.session_state.chats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def new_chat(subj):
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {
        "title": "New chat",
        "subject": subj,
        "created": time.time(),
        "messages": [],
    }
    st.session_state.current = cid
    save_chats()


def chat_to_markdown(chat):
    lines = [f"# {chat['title']}", "", f"*Subject: {chat['subject']}*", ""]
    for m in chat["messages"]:
        who = "You" if m["role"] == "user" else "Tutor"
        lines += [f"**{who}:**", "", m["content"], "", "---", ""]
    return "\n".join(lines)


# ---------- Study notes ----------
def extract_text(uploaded):
    if uploaded.name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(uploaded)
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    return uploaded.getvalue().decode("utf-8", errors="ignore")


def list_notes():
    return sorted(p.stem for p in NOTES_DIR.glob("*.txt"))


def build_system(subj, selected_notes):
    system = SUBJECTS.get(subj, {"prompt": BASE})["prompt"]
    texts, total = [], 0
    for name in selected_notes:
        f = NOTES_DIR / f"{name}.txt"
        if not f.exists():
            continue
        room = MAX_NOTES_CHARS - total
        if room <= 0:
            break
        t = f.read_text(encoding="utf-8", errors="ignore")[:room]
        total += len(t)
        texts.append(f"=== NOTES: {name} ===\n{t}")
    if texts:
        system += (
            "\n\nThe student has shared study material below. Prefer answering from it "
            "and say which note you used. If it does not cover the question, say so "
            "clearly, then answer from general knowledge.\n\n" + "\n\n".join(texts)
        )
    return system


def stream_reply(gchat, parts):
    for chunk in gchat.send_message_stream(parts):
        if chunk.text:
            yield chunk.text


# ---------- Button callbacks ----------
def pick_subject(s):
    st.session_state.new_subject = s


def ask(text):
    st.session_state.pending = text


# ---------- State ----------
if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
    st.session_state.current = None
if "up_key" not in st.session_state:
    st.session_state.up_key = 0
if "new_subject" not in st.session_state:
    st.session_state.new_subject = next(iter(SUBJECTS))
if "flash" in st.session_state:
    st.toast(st.session_state.pop("flash"))

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🎓 Doubt Solver")
    if st.button("➕ New chat", use_container_width=True, type="primary"):
        st.session_state.current = None
        st.rerun()

    subj = st.selectbox("Subject for new chats", list(SUBJECTS), key="new_subject")

    image = st.file_uploader(
        "📷 Attach a photo of the problem", type=["png", "jpg", "jpeg"]
    )
    if image:
        st.caption("Remove the photo with the X after it has been answered.")

    with st.expander("📚 My notes / syllabus"):
        if PUBLIC_MODE:
            st.caption("Notes are turned off in the public version.")
        else:
            files = st.file_uploader(
                "Upload PDF or text notes",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key=f"notes_up_{st.session_state.up_key}",
            )
            if files and st.button("Add to my notes", use_container_width=True):
                added = 0
                for f in files:
                    try:
                        text = extract_text(f).strip()
                        if text:
                            (NOTES_DIR / f"{Path(f.name).stem}.txt").write_text(
                                text, encoding="utf-8"
                            )
                            added += 1
                        else:
                            st.warning(f"No readable text in {f.name} (scanned PDF?).")
                    except Exception as e:
                        st.error(f"Could not read {f.name}: {e}")
                if added:
                    st.session_state.flash = f"✅ Added {added} note file(s)"
                st.session_state.up_key += 1
                st.rerun()

            notes = list_notes()
            st.multiselect("Use these notes for answers", notes, key="active_notes")
            if notes:
                to_delete = st.selectbox("Delete a note", ["—"] + notes)
                if to_delete != "—" and st.button("Delete selected note"):
                    (NOTES_DIR / f"{to_delete}.txt").unlink(missing_ok=True)
                    st.session_state.flash = "🗑️ Note deleted"
                    st.rerun()
            else:
                st.caption("No notes yet. Upload a PDF or text file above.")
    selected_notes = [n for n in st.session_state.get("active_notes", []) if n in list_notes()]

    st.divider()
    st.markdown("#### 🕘 History")
    if PUBLIC_MODE:
        st.caption("Chats are kept only while this page stays open.")
    query = st.text_input("Search", placeholder="🔍 Search chats", label_visibility="collapsed")
    if not st.session_state.chats:
        st.caption("No chats yet.")

    ordered = sorted(
        st.session_state.chats.items(), key=lambda kv: kv[1]["created"], reverse=True
    )
    q = query.strip().lower()
    if q:
        ordered = [
            (cid, c)
            for cid, c in ordered
            if q in c["title"].lower()
            or any(q in m["content"].lower() for m in c["messages"])
        ]
        if not ordered:
            st.caption("No matching chats.")

    for cid, c in ordered:
        col1, col2 = st.columns([5, 1])
        if col1.button(
            c["title"],
            key=f"open_{cid}",
            use_container_width=True,
            type="primary" if cid == st.session_state.current else "secondary",
        ):
            st.session_state.current = cid
            st.rerun()
        if col2.button("🗑️", key=f"del_{cid}"):
            del st.session_state.chats[cid]
            if st.session_state.current == cid:
                st.session_state.current = None
            save_chats()
            st.session_state.flash = "🗑️ Chat deleted"
            st.rerun()

# ---------- Main area ----------
cid = st.session_state.current
chat = st.session_state.chats.get(cid) if cid else None
has_messages = bool(chat and chat["messages"])

if not has_messages:
    st.markdown(
        '<div class="hero-title">What do you want to learn today?</div>'
        '<div class="hero-sub">Pick a subject, ask anything, or upload a photo of your problem.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-label">Choose a subject</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for i, s in enumerate(SUBJECTS):
        cols[i % 3].button(
            s,
            key=f"subj_{i}",
            use_container_width=True,
            type="primary" if s == subj else "secondary",
            on_click=pick_subject,
            args=(s,),
        )

    st.markdown(f'<div class="section-label">Try asking · {subj}</div>', unsafe_allow_html=True)
    starters = SUBJECTS[subj]["starters"]
    cols = st.columns(len(starters))
    for i, text in enumerate(starters):
        cols[i].button(
            text, key=f"starter_{i}", use_container_width=True, on_click=ask, args=(text,)
        )
else:
    st.markdown(f"### {chat['title']}")
    st.caption(f"Subject: {chat['subject']}")
    with st.expander("✏️ Rename or export this chat"):
        new_title = st.text_input("Chat title", value=chat["title"], key=f"rename_{cid}")
        if st.button("Save title"):
            chat["title"] = new_title.strip() or chat["title"]
            save_chats()
            st.session_state.flash = "✅ Title saved"
            st.rerun()
        safe = "".join(ch for ch in chat["title"] if ch.isalnum() or ch in " -_").strip()
        st.download_button(
            "⬇️ Download as notes (.md)",
            data=chat_to_markdown(chat),
            file_name=f"{safe or 'chat'}.md",
            mime="text/markdown",
        )

    for m in chat["messages"]:
        with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
            st.markdown(m["content"])

    if chat["messages"][-1]["role"] == "assistant":
        chip_cols = st.columns(len(FOLLOWUPS))
        for i, (label, text) in enumerate(FOLLOWUPS.items()):
            chip_cols[i].button(
                label,
                key=f"chip_{i}_{len(chat['messages'])}",
                use_container_width=True,
                on_click=ask,
                args=(text,),
            )

if selected_notes:
    st.caption(f"📚 Answering with {len(selected_notes)} note file(s)")

typed = st.chat_input("Type your doubt here...")
prompt = typed or st.session_state.pop("pending", None)

if prompt:
    if not chat:
        new_chat(subj)
        cid = st.session_state.current
        chat = st.session_state.chats[cid]

    first_message = not chat["messages"]
    if first_message:
        chat["subject"] = subj
        chat["title"] = prompt[:35] + ("…" if len(prompt) > 35 else "")

    # Rebuild the model's memory from the saved messages
    history = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in chat["messages"]
    ]
    system = build_system(chat["subject"], selected_notes)

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)
        if image:
            st.image(image, width=250)

    reply = None
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            gchat = client.chats.create(
                model=MODEL,
                config=types.GenerateContentConfig(system_instruction=system),
                history=history,
            )
            parts = [prompt]
            if image:
                parts.insert(
                    0, types.Part.from_bytes(data=image.getvalue(), mime_type=image.type)
                )
            reply = st.write_stream(stream_reply(gchat, parts))
        except Exception as e:
            st.error(f"Sorry, something went wrong: {e}")

    if reply:
        saved_prompt = prompt + ("\n\n*(photo attached)*" if image else "")
        chat["messages"].append({"role": "user", "content": saved_prompt})
        chat["messages"].append({"role": "assistant", "content": reply})
        save_chats()
        st.rerun()
    elif first_message:
        # nothing was answered, so don't keep an empty chat around
        st.session_state.chats.pop(cid, None)
        st.session_state.current = None
        save_chats()
