"""Orbit AI: a Streamlit chat app powered by the Gemini API.

Setup
-----
    pip install streamlit google-genai
    export GEMINI_API_KEY="your-key"        (or add it to .streamlit/secrets.toml)
    streamlit run orbit_ai.py

On Streamlit Cloud: Settings -> Secrets:
    GEMINI_API_KEY = "..."

Chats live in your browser session only (nothing is saved on the server).
Use "Export chat" or "Backup" to keep them.
"""

import json
import os
import re
import time

import streamlit as st

# ---------------------------------------------------------------- config
# Check names at https://ai.google.dev/gemini-api/docs/models and edit if Google renames one.
MODELS = {
    "Fast": "gemini-3.8-flash",
    "Balanced": "gemini-3.6-flash",
    "Lightest": "gemini-3.5-flash-lite",
}
MODEL_ORDER = list(MODELS.values())          # fallback order when a model is busy
MAX_TOKENS = 2048
HISTORY_LIMIT = 14                           # past messages sent to the model
RETRIES = 3                                  # per model, waits 1s then 2s

PERSONAS = {
    "Friendly Guide": ("🪐", "You are a warm, concise, helpful assistant."),
    "Coder": ("💻", "You are a precise coding assistant. Give correct code with short explanations."),
    "Tutor": ("📚", "You are a patient tutor. Explain step by step with simple examples."),
    "Storyteller": ("🌌", "You are an imaginative writer. Use vivid, original language."),
}
STYLES = {
    "Short": "Keep answers to one to three sentences.",
    "Balanced": "Answer directly in a few sentences unless asked for detail.",
    "Detailed": "Give thorough, well-organized answers with examples.",
}
THEMES = {
    "Midnight": dict(bg="#0b0f1a", panel="#141a2b", text="#e8ecff", muted="#8f9bc7", accent="#7c9cff"),
    "Paper": dict(bg="#faf9f5", panel="#ffffff", text="#2b2a25", muted="#73726c", accent="#c6613f"),
    "Forest": dict(bg="#0e1a14", panel="#15261d", text="#e6f5ec", muted="#8db5a0", accent="#4ade80"),
}
GREETING = "Hi! I'm Orbit. What are we working on?"
STARTERS = [
    "Explain how rockets reach orbit",
    "Help me write a polite follow-up email",
    "Give me a 20-minute home workout",
    "Teach me 5 useful Spanish phrases",
    "Quiz me on world capitals",
    "Suggest a weekend project for a beginner coder",
]
NOTE_NO_LIVE_DATA = (" You cannot look up live information. For current events, prices or scores, "
                     "say so briefly and offer another way to help instead of guessing.")

st.set_page_config(page_title="Orbit AI", page_icon="🪐", layout="centered")

# ---------------------------------------------------------------- client
def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


@st.cache_resource
def get_client(key):
    from google import genai
    return genai.Client(api_key=key)


API_KEY = get_api_key()
client = get_client(API_KEY) if API_KEY else None
if client:
    from google.genai import types

# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("theme", "Midnight")
ss.setdefault("style", "Balanced")
ss.setdefault("about", "")


def short(text, n=28):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def new_chat():
    ss.next_id = ss.get("next_id", 0) + 1
    ss.chats[ss.next_id] = {
        "title": "New chat",
        "persona": "Friendly Guide",
        "model": "Fast",
        "messages": [{"role": "assistant", "content": GREETING}],
    }
    ss.current = ss.next_id


if "chats" not in ss:
    ss.chats = {}
    new_chat()

chat = ss.chats[ss.current]
messages = chat["messages"]
icon, persona_prompt = PERSONAS[chat["persona"]]

# ---------------------------------------------------------------- styling
t = THEMES[ss.theme]
st.markdown(f"""
<style>
.stApp {{ background: {t['bg']}; color: {t['text']}; }}
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp span,
[data-testid="stMarkdownContainer"] {{ color: {t['text']}; }}
[data-testid="stSidebar"] {{ background: {t['panel']}; }}
[data-testid="stChatMessage"] {{ background: {t['panel']}; border-radius: 16px; padding: .8rem 1rem; }}
[data-testid="stCaptionContainer"] * {{ color: {t['muted']} !important; }}
.stButton > button {{ border-radius: 12px; border: 1px solid {t['muted']}55; background: transparent; color: {t['text']}; }}
.stButton > button:hover {{ border-color: {t['accent']}; color: {t['accent']}; }}
.hero {{ text-align: center; margin-bottom: 1rem; }}
.hero h1 {{ color: {t['accent']}; margin: 0; }}
#MainMenu, footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- model call
def is_busy(exc):
    s = str(exc)
    return any(c in s for c in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))


def build_system():
    system = persona_prompt + " " + STYLES[ss.style]
    if ss.about.strip():
        system += " About the user: " + ss.about.strip()[:400]
    return system + NOTE_NO_LIVE_DATA


def build_contents():
    history = [m for m in messages if m["content"] and not m.get("error")][-HISTORY_LIMIT:]
    while history and history[0]["role"] != "user":
        history = history[1:]
    return [types.Content(role="user" if m["role"] == "user" else "model",
                          parts=[types.Part(text=m["content"])]) for m in history]


def stream_reply(info):
    """Yield reply text. Retries busy models, then falls back to the others.
    Always yields *something* explaining itself if the model returns no text."""
    contents, system = build_contents(), build_system()
    chosen = MODELS[chat["model"]]
    order = [chosen] + [m for m in MODEL_ORDER if m != chosen]
    last_error = None

    for model in order:
        fast, attempt = True, 0
        while attempt < RETRIES:
            config = types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=MAX_TOKENS,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL") if fast else None,
            )
            got_text, finish, block = False, None, None
            try:
                for chunk in client.models.generate_content_stream(model=model, contents=contents, config=config):
                    if chunk.text:
                        got_text = True
                        info["used"] = model
                        yield chunk.text
                    try:
                        finish = chunk.candidates[0].finish_reason or finish
                    except Exception:
                        pass
                    try:
                        block = chunk.prompt_feedback.block_reason or block
                    except Exception:
                        pass
            except Exception as exc:
                if got_text:                       # failed mid-reply: keep what we have
                    raise
                if is_busy(exc):
                    last_error = exc
                    attempt += 1
                    if attempt < RETRIES:
                        time.sleep(2 ** (attempt - 1))
                    continue
                if fast:                           # model may not accept the thinking setting
                    fast = False
                    continue
                raise

            if got_text:
                if finish and "MAX_TOKENS" in str(finish):
                    yield "\n\n*(Cut off at the length limit. Ask me to continue.)*"
                return

            # Stream ended with no text: explain it instead of showing a blank reply
            reason = str(block or finish or "")
            if block or any(k in reason for k in ("SAFETY", "PROHIBITED", "RECITATION", "BLOCKLIST")):
                info["error"] = True
                yield f"*Gemini didn't return an answer ({reason}). Try rephrasing.*"
                return
            last_error = RuntimeError(f"empty reply (finish={finish or 'none'})")
            attempt += 1                           # transient: retry, then fall back

    raise last_error or RuntimeError("No model is available right now.")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🪐 Orbit AI")
    if st.button("✨ New chat", use_container_width=True):
        if len(messages) > 1:
            new_chat()
        st.rerun()

    search = st.text_input("Search chats", placeholder="🔍 Search", label_visibility="collapsed").strip().lower()
    st.caption("Recents")
    for cid in reversed(list(ss.chats)):
        c = ss.chats[cid]
        if search and search not in c["title"].lower() and not any(search in m["content"].lower() for m in c["messages"]):
            continue
        cols = st.columns([5, 1])
        if cols[0].button(f"💬 {c['title']}", key=f"open_{cid}", use_container_width=True,
                          type="primary" if cid == ss.current else "secondary"):
            ss.current = cid
            st.rerun()
        if cols[1].button("🗑", key=f"del_{cid}"):
            del ss.chats[cid]
            if not ss.chats:
                new_chat()
            elif ss.current == cid:
                ss.current = next(reversed(ss.chats))
            st.rerun()

    st.divider()
    with st.popover("🎭 Personality & model", use_container_width=True):
        chat["persona"] = st.selectbox("Personality", list(PERSONAS), index=list(PERSONAS).index(chat["persona"]),
                                       format_func=lambda p: f"{PERSONAS[p][0]} {p}", key=f"persona_{ss.current}")
        chat["model"] = st.selectbox("Model", list(MODELS), index=list(MODELS).index(chat["model"]),
                                     key=f"model_{ss.current}")
    with st.popover("⚙️ Settings", use_container_width=True):
        st.selectbox("Theme", list(THEMES), key="theme")
        st.selectbox("Reply style", list(STYLES), key="style")
        st.text_area("About you (used in every chat)", key="about", max_chars=400, height=90)

    slug = re.sub(r"[^a-z0-9]+", "-", chat["title"].lower()).strip("-") or "chat"
    md = "\n\n".join(f"**{'You' if m['role'] == 'user' else 'Orbit'}:** {m['content']}" for m in messages)
    st.download_button("📥 Export chat", f"# {chat['title']}\n\n{md}", f"orbit-{slug}.md",
                       "text/markdown", use_container_width=True, disabled=len(messages) < 2)
    backup = json.dumps({"app": "orbit-ai", "chats": list(ss.chats.values())}, ensure_ascii=False, indent=1)
    st.download_button("💾 Backup all chats", backup, "orbit-backup.json", "application/json",
                       use_container_width=True)
    if st.button("🧹 Clear this chat", use_container_width=True, disabled=len(messages) < 2):
        chat.update(title="New chat", messages=[{"role": "assistant", "content": GREETING}])
        st.rerun()

# ---------------------------------------------------------------- main page
st.markdown(f'<div class="hero"><h1>🪐 Orbit AI</h1></div>', unsafe_allow_html=True)
st.caption(f"{icon} {chat['persona']} · {chat['model']} model" if client else "Offline: add GEMINI_API_KEY to enable the AI")

if client is None:
    st.warning("No API key found. Set GEMINI_API_KEY (environment variable or Streamlit secrets) and reload.")

for m in messages:
    with st.chat_message(m["role"], avatar="🧑‍🚀" if m["role"] == "user" else icon):
        st.markdown(m["content"])

prompt = st.chat_input("Message Orbit...", disabled=client is None)

if len(messages) == 1 and not prompt:
    st.caption("Try one of these:")
    cols = st.columns(2)
    for i, text in enumerate(STARTERS[:4]):
        if cols[i % 2].button(text, key=f"starter_{i}", use_container_width=True):
            prompt = text

if prompt:
    messages.append({"role": "user", "content": prompt})
    if chat["title"] == "New chat":
        chat["title"] = short(prompt)
    with st.chat_message("user", avatar="🧑‍🚀"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=icon):
        info, text = {}, ""
        try:
            with st.spinner("Thinking..."):
                gen = stream_reply(info)
                first = next(gen, "")            # wait for the first words

            def rest():
                yield first
                yield from gen
            text = st.write_stream(rest())
            text = text if isinstance(text, str) and text.strip() else "Sorry, I couldn't get a reply. Please try again."
        except Exception as exc:
            info["error"] = True
            text = f"Sorry, I couldn't reach the AI ({type(exc).__name__}: {str(exc)[:200]})"
            st.error(text)
        used = info.get("used")
        if used and used != MODELS[chat["model"]]:
            st.caption(f"⚡ {chat['model']} was busy, so another model answered.")
    # errors are flagged so they never get sent back to the model as history
    messages.append({"role": "assistant", "content": text, "error": bool(info.get("error"))})
    st.rerun()
