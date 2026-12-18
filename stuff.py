"""Orbit AI: a smooth, Claude/Gemini-style chat app powered by the Gemini API.

Setup
-----
    pip install streamlit google-genai
    export GEMINI_API_KEY="your-key"          (or .streamlit/secrets.toml)
    streamlit run orbit_ai.py

Streamlit Cloud -> Settings -> Secrets:
    GEMINI_API_KEY = "..."      (without it, a simple offline bot answers)

Chats live in your browser session only (nothing is saved on the server), so use
"Export chat" or "Backup & restore" to keep them. Your settings are remembered
in a browser cookie.
"""

import ast
import base64
import datetime
import html
import itertools
import json
import operator
import os
import random
import re
import threading
import time
import zlib

import streamlit as st
import streamlit.components.v1 as components

# ==========================================================================
# Configuration
# ==========================================================================

# Check names at https://ai.google.dev/gemini-api/docs/models and edit if Google
# renames or retires one. If the chosen model is busy, the app tries the others.
MODELS = {
    "Gemini 3.8 Flash": "gemini-3.8-flash",
    "Gemini 3.6 Flash": "gemini-3.6-flash",
    "Gemini 3.5 Flash-Lite (lightest)": "gemini-3.5-flash-lite",
    "Gemini 3.1 Flash-Lite": "gemini-3.1-flash-lite",
}
DEFAULT_MODEL = "Gemini 3.8 Flash"
MODEL_ORDER = list(MODELS.values())
MODEL_LABEL = {v: k for k, v in MODELS.items()}

MAX_TOKENS = 2048        # max reply length; too low cuts answers off mid-sentence
HISTORY_LIMIT = 12       # past messages sent to the model (fewer = faster)
RETRIES = 3              # tries per model before moving on (waits 1s, 2s)
MAX_ABOUT = 500
MAX_NAME = 40
MAX_CHATS = 30
MAX_CUSTOM_PERSONAS = 8
MAX_FILE_BYTES = 10 * 1024 * 1024
DEFAULT_TITLE = "New chat"

PERSONAS = {
    "Helpful Assistant": {
        "icon": "🪐",
        "prompt": "You are a helpful, friendly, and concise assistant.",
    },
    "Creative Writer": {
        "icon": "🖋️",
        "prompt": "You are an imaginative creative writing assistant. Favor vivid, original language.",
    },
    "Code Helper": {
        "icon": "👩‍💻",
        "prompt": "You are a precise coding assistant. Give clear, correct code with brief explanations.",
    },
    "Study Buddy": {
        "icon": "📖",
        "prompt": "You are a patient tutor. Explain concepts step by step with simple examples.",
    },
    "Cubing Master": {
        "icon": "🧊",
        "prompt": "You are a speedcubing master with 10 world records. Give clear, helpful advice and show algorithms with proper recognition.",
    },
}

}
DEFAULT_PERSONA = "Helpful Assistant"

NO_LIVE_DATA_NOTE = (
    " You do not have access to live web search or real-time data. If asked about current events, "
    "news, live prices or scores, politely say you can't look that up and offer another way to help "
    "instead of guessing."
)
STYLES = {
    "Brief": "Keep answers very short: one to three sentences.",
    "Balanced": "Answer directly and briefly (a few sentences) unless the user asks for detail.",
    "Detailed": "Give thorough, well-organized answers with examples where helpful.",
}
SPEEDS = {  # characters per update, seconds between updates
    "Instant": (10**9, 0.0), "Fast": (8, 0.008), "Normal": (4, 0.015), "Slow": (2, 0.03),
}

# Every theme has the same keys. Light/dark Claude and Gemini looks plus a neon one.
THEMES = {
    # The hybrids: Claude's warm neutrals and orange + Gemini's blue-violet-coral gradient (g1..g3)
    "Orbit Dark": dict(scheme="dark", bg="#201f1d", panel="#2a2927", text="#f3f1ea", muted="#a9a69b",
                       accent="#e08462", accent2="#b48cf0", accent3="#6ea0ff", g1="#6ea0ff", g2="#b48cf0", g3="#f08a6a",
                       surface="#2e2d2a", strong="#3b3935", border="rgba(243,241,234,.12)", side="#191817",
                       hover="rgba(255,255,255,.07)", active="rgba(224,132,98,.18)", shadow="rgba(0,0,0,.4)",
                       inbox="#2e2d2a", user="#34322e"),
    "Orbit Light": dict(scheme="light", bg="#faf9f5", panel="#ffffff", text="#2b2a25", muted="#74736c",
                        accent="#d97757", accent2="#a06cd5", accent3="#4f8cff", g1="#4f8cff", g2="#a06cd5", g3="#e8795c",
                        surface="#f0eee6", strong="#e6e3d8", border="rgba(31,30,29,.12)", side="#f3f1ea",
                        hover="rgba(31,30,29,.06)", active="rgba(217,119,87,.14)", shadow="rgba(31,30,29,.10)",
                        inbox="#f0eee6", user="#ebe8dd"),
    "Claude Light": dict(scheme="light", bg="#faf9f5", panel="#ffffff", text="#2b2a25", muted="#73726c",
                         accent="#c6613f", accent2="#d97757", accent3="#e58e6e", surface="#f0eee6", strong="#e8e5d9",
                         border="rgba(31,30,29,.14)", side="#f5f4ed", hover="rgba(31,30,29,.06)",
                         active="rgba(31,30,29,.09)", shadow="rgba(31,30,29,.10)", inbox="#ffffff", user="#f0eee6"),
    "Claude Dark": dict(scheme="dark", bg="#262624", panel="#30302e", text="#faf9f5", muted="#a8a59b",
                        accent="#d97757", accent2="#e58e6e", accent3="#f0a98c", surface="#30302e", strong="#3b3a37",
                        border="rgba(222,220,209,.15)", side="#1f1e1d", hover="rgba(255,255,255,.07)",
                        active="rgba(255,255,255,.10)", shadow="rgba(0,0,0,.35)", inbox="#30302e", user="#30302e"),
    "Gemini Light": dict(scheme="light", bg="#ffffff", panel="#f0f4f9", text="#1f1f1f", muted="#5f6368",
                         accent="#1a73e8", accent2="#9b72cb", accent3="#d96570", surface="#e9eef6", strong="#dde3ea",
                         border="rgba(60,64,67,.18)", side="#f0f4f9", hover="rgba(60,64,67,.07)",
                         active="rgba(26,115,232,.12)", shadow="rgba(60,64,67,.12)", inbox="#f0f4f9", user="#e9eef6"),
    "Gemini Dark": dict(scheme="dark", bg="#131314", panel="#1e1f20", text="#e3e3e3", muted="#9aa0a6",
                        accent="#8ab4f8", accent2="#c58af9", accent3="#f28b82", surface="#282a2c", strong="#333537",
                        border="rgba(232,234,237,.14)", side="#1e1f20", hover="rgba(255,255,255,.07)",
                        active="rgba(138,180,248,.16)", shadow="rgba(0,0,0,.4)", inbox="#1e1f20", user="#282a2c"),
    "Nova Neon": dict(scheme="dark", bg="#070a16", panel="#10162c", text="#e8ecff", muted="#8f9bc7",
                      accent="#8b5cff", accent2="#38e8ff", accent3="#ff4fd8", surface="#161d3a", strong="#212a52",
                      border="rgba(140,160,255,.20)", side="#0b1022", hover="rgba(255,255,255,.07)",
                      active="rgba(139,92,255,.22)", shadow="rgba(0,0,0,.4)", inbox="#10162c", user="#161d3a"),
}
DEFAULT_THEME = "Orbit Dark"

SUGGESTION_POOL = [  # (icon, prompt) shown as cards on the welcome screen
    ("🌌", "Explain black holes like I'm 10"), ("🍗", "Give me 3 dinner ideas using chicken"),
    ("✉️", "Help me write a polite follow-up email"), ("🚀", "What's a fun fact about space?"),
    ("🌍", "Quiz me on world capitals"), ("🗼", "Help me plan a 3-day trip to Tokyo"),
    ("🌐", "Explain how the internet works"), ("🤖", "Write a short bedtime story about a robot"),
    ("🇪🇸", "Teach me 5 useful Spanish phrases"), ("💻", "How do I start learning to code?"),
    ("💪", "Give me a 20-minute home workout"), ("🐶", "Suggest a name for my new puppy"),
]
GREETING = "Hi! How can I help you today?"
GREETING_MSG = {"role": "assistant", "content": GREETING}
USER_AVATAR = "🧑‍🚀"
FILE_TYPES = ["png", "jpg", "jpeg", "webp", "pdf", "txt", "md", "csv"]
MIME_BY_EXT = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp",
               "pdf": "application/pdf", "txt": "text/plain", "md": "text/plain", "csv": "text/plain"}

st.set_page_config(page_title="Orbit AI", page_icon="✦", layout="centered")

# ==========================================================================
# Offline helpers: instant math and a tiny rule-based bot (used without an API key)
# ==========================================================================

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def _calc(node):
    if isinstance(node, ast.Expression):
        return _calc(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 100 or abs(a) > 10**6):
            raise ValueError("too big")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _calc(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    raise ValueError("unsupported")


def try_math(text):
    """Exact answer for plain arithmetic like '12 * (3 + 4)', else None."""
    expr = text.strip().rstrip("=?").strip().replace("×", "*").replace("÷", "/").replace("^", "**")
    if not re.fullmatch(r"[\d\s.+\-*/%()]+", expr) or not re.search(r"[\d)]\s*(\*\*|[+\-*/%])\s*[\d(.\-+]", expr):
        return None
    try:
        value = _calc(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return "I can't divide by zero."
    except Exception:
        return None
    shown = int(value) if isinstance(value, float) and value.is_integer() else value
    shown = f"{shown:.10g}" if isinstance(shown, float) else str(shown)
    return f"**{' '.join(expr.split())} = {shown}**"


JOKES = ["Why did the robot go on vacation? It needed to recharge.",
         "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads.",
         "Why do programmers prefer dark mode? Because light attracts bugs."]


class ChatBot:
    """Very small offline fallback."""

    def __init__(self):
        self.name = None

    def reply(self, text):
        t = text.lower().strip()
        m = re.search(r"my name is ([a-z][a-z' -]{0,30})", t)
        if m:
            self.name = m.group(1).strip().title()
            return f"Nice to meet you, {self.name}!"
        if re.search(r"what('s| is) my name", t):
            return f"Your name is {self.name}." if self.name else "You haven't told me your name yet."
        if re.search(r"\b(hi|hello|hey)\b", t):
            return "Hello! I'm in offline mode, so my answers are simple. Add a Gemini API key to unlock the full AI."
        if "joke" in t:
            return random.choice(JOKES)
        if "time" in t:
            return f"It's {time.strftime('%H:%M')} on the server."
        if "help" in t:
            return "Offline I can do math (try `12 * (3 + 4)`), tell jokes and remember your name. Add GEMINI_API_KEY for everything else."
        return "I'm in offline mode and don't know that one. Add a GEMINI_API_KEY to enable the full AI."


# ==========================================================================
# Styling
# ==========================================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:wght@400;500&display=swap');

html, body, .stApp, .stMarkdown, p, label, button, textarea, input { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: var(--bg) !important; color: var(--text); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp strong,
.stApp em, .stApp td, .stApp th, [data-testid="stMarkdownContainer"] { color: var(--text); }
.stApp a { color: var(--accent); }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: "Material Symbols Rounded" !important; }

/* Smoothness: no dimming of old content while the page reruns, no "running" badge */
[data-stale="true"], [data-stale="true"] * { opacity: 1 !important; transition: none !important; }
[data-testid="stStatusWidget"], #MainMenu, footer, [data-testid="stDecoration"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stElementContainer"]:has(style) { display: none; }
.block-container { padding-top: 1.6rem; padding-bottom: 8rem; max-width: 780px; }
html { scroll-behavior: smooth; }

/* Top status line and welcome screen */
.topbar { display: flex; justify-content: center; margin-bottom: .4rem; }
.pill { display: inline-flex; align-items: center; gap: .5rem; padding: .25rem .8rem; border-radius: 999px;
        font-size: .76rem; color: var(--muted); background: var(--surface); border: 1px solid var(--border); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: #34d399; animation: pulse 2.4s ease-in-out infinite; }
.dot.off { background: #fbbf24; }
.welcome { margin: 3.5rem 0 1.6rem 0; animation: rise .7s cubic-bezier(.2,.8,.2,1) both; }
.welcome .spark { font-size: 1.7rem; background: linear-gradient(135deg, var(--g1), var(--g2), var(--g3));
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; line-height: 1; margin-bottom: .6rem; }
.welcome h1 { font-family: 'Source Serif 4', Georgia, serif; font-weight: 400; margin: 0; padding: 0;
  font-size: clamp(2.3rem, 7vw, 3.5rem); letter-spacing: -.02em; line-height: 1.12;
  background: linear-gradient(100deg, var(--g1), var(--g2) 55%, var(--g3));
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.welcome p { color: var(--muted); font-size: 1.35rem; margin: .25rem 0 0 0; font-family: 'Source Serif 4', Georgia, serif; }

/* Messages: replies are plain text on the page, yours sit in a soft bubble */
[data-testid="stChatMessage"] { background: transparent; border: 0; box-shadow: none; padding: .55rem .25rem; }
[data-testid="stChatMessage"], [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] strong, [data-testid="stChatMessage"] em,
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2, [data-testid="stChatMessage"] h3 { color: var(--text) !important; }
[data-testid="stChatMessage"] p { line-height: 1.7; }
/* Assistant avatar: Gemini's gradient sparkle instead of an emoji tile */
[data-testid="stChatMessage"] > div:first-child { background: transparent !important; border: 0 !important;
  position: relative; width: 2rem; min-width: 2rem; }
[data-testid="stChatMessage"] > div:first-child > * { visibility: hidden; }
[data-testid="stChatMessage"] > div:first-child::before { content: "✦"; position: absolute; inset: 0; text-align: center;
  font-size: 1.4rem; line-height: 2rem; background: linear-gradient(135deg, var(--g1), var(--g2), var(--g3));
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
/* Your messages: a soft bubble on the right */
[data-testid="stChatMessage"]:has(.user-msg) { background: var(--user); border-radius: 22px 22px 6px 22px;
  padding: .7rem 1.1rem; width: fit-content; max-width: 85%; margin-left: auto; }
[data-testid="stChatMessage"]:has(.user-msg):has([data-testid="stTextArea"]) { width: 100%; max-width: 100%; }
[data-testid="stChatMessage"]:has(.user-msg) > div:first-child { display: none; }
[data-testid="stElementContainer"]:has(.user-msg) { display: none; }
[data-testid="stChatMessage"] code { color: var(--accent); background: var(--surface); border-radius: 6px; }
[data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code { background: var(--surface) !important; color: var(--text) !important; }

/* "Thinking" shimmer while waiting for the first words */
.thinking { display: inline-flex; align-items: center; gap: .55rem; font-weight: 500; }
.thinking .spin { display: inline-block; font-size: 1.25rem; line-height: 1; animation: spin 1.8s linear infinite;
  background: linear-gradient(135deg, var(--g1), var(--g2), var(--g3)); -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; }
.thinking .txt { background: linear-gradient(90deg, var(--muted) 20%, var(--text) 50%, var(--muted) 80%); background-size: 250% auto;
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; animation: shimmer 1.8s linear infinite; }
.attach-tag, .fallback-note { display: inline-flex; align-items: center; gap: .35rem; margin-top: .45rem; padding: .15rem .7rem;
  border-radius: 999px; font-size: .75rem; background: var(--surface); border: 1px solid var(--border); color: var(--text); }

/* Buttons */
.stButton, [data-testid="stButton"], .stDownloadButton, [data-testid="stPopover"],
[data-testid="stColumn"] [data-testid="stElementContainer"], [data-testid="stSidebar"] [data-testid="stElementContainer"] { width: 100% !important; }
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] > button, [data-testid="stPopover"] button {
  width: 100%; border-radius: 14px; border: 1px solid var(--border); background: transparent !important; color: var(--text) !important;
  padding: .6rem 1rem; font-weight: 500; transition: background .2s ease, border-color .2s ease; }
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPopover"] button:hover {
  border-color: var(--accent); background: var(--hover) !important; }
.stButton > button p, .stDownloadButton > button p, [data-testid="stPopover"] button p { color: inherit !important; }
.stButton > button:disabled, .stDownloadButton > button:disabled { opacity: .4; }
[data-testid="stFormSubmitButton"] button { background: var(--accent) !important; color: #fff !important; border: 0 !important; }

/* Suggestion cards on the welcome screen */
[class*="st-key-sugg"] button { text-align: left; justify-content: flex-start; align-items: flex-start; min-height: 6rem;
  padding: 1rem 1.2rem; background: var(--surface) !important; border: 0; border-radius: 20px; font-weight: 400; line-height: 1.4; }
[class*="st-key-sugg"] button:hover { background: var(--strong) !important; transform: translateY(-1px); }

/* Message toolbar (copy / listen / regenerate / rate / edit) */
[class*="st-key-regen_"] button, [class*="st-key-editbtn_"] button, [class*="st-key-save_edit_"] button,
[class*="st-key-cancel_edit_"] button, [class*="st-key-rate_"] button, [data-testid="stChatMessage"] [data-testid="stPopover"] button {
  padding: .3rem .45rem; font-size: 1rem; border-radius: 999px; min-height: 0; border-color: transparent; opacity: .7; }
[class*="st-key-regen_"] button:hover, [class*="st-key-editbtn_"] button:hover, [class*="st-key-rate_"] button:hover,
[data-testid="stChatMessage"] [data-testid="stPopover"] button:hover { opacity: 1; }

/* Message box: a rounded pill with a soft shadow */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent !important; }
[data-testid="stBottom"]::after { content: "Orbit can make mistakes. Check important info."; display: block; text-align: center;
  font-size: .72rem; color: var(--muted); padding: .45rem 0 .7rem 0; }
[data-testid="stChatInput"] { background: var(--inbox); border: 1px solid transparent; border-radius: 32px;
  box-shadow: 0 2px 22px var(--shadow); transition: box-shadow .25s ease, border-color .25s ease; }
[data-testid="stChatInput"]:focus-within { border-color: rgba(var(--accent-rgb), .55);
  box-shadow: 0 2px 26px var(--shadow), 0 0 0 3px rgba(var(--accent-rgb), .15); }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background: var(--inbox) !important; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; background: transparent !important; caret-color: var(--accent); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; opacity: 1; }
[data-testid="stChatInput"] button { background: var(--accent); border: 0; border-radius: 50%; }

/* Sidebar: flat, quiet, left-aligned */
[data-testid="stSidebar"] { background: var(--side) !important; border-right: 1px solid var(--border); }
.side-title { font-family: 'Source Serif 4', Georgia, serif; font-weight: 500; font-size: 1.35rem; margin-bottom: .6rem; }
.side-title .logo { background: linear-gradient(135deg, var(--g1), var(--g2), var(--g3));
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.chats-label { font-size: .78rem; color: var(--muted); margin: 1.1rem 0 .3rem .2rem; }
.pinned-label { color: var(--muted); font-size: .72rem; margin: .5rem 0 .2rem .1rem; }
[data-testid="stSidebar"] .stButton > button, [data-testid="stSidebar"] .stDownloadButton > button,
[data-testid="stSidebar"] [data-testid="stPopover"] button { border: 0 !important; border-radius: 999px; padding: .5rem 1rem;
  font-weight: 400; justify-content: flex-start; text-align: left; }
[data-testid="stSidebar"] button > div, [data-testid="stSidebar"] button [data-testid="stMarkdownContainer"] {
  justify-content: flex-start !important; text-align: left !important; width: 100%; }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] { background: var(--active) !important; border: 0 !important; }
[data-testid="stSidebar"] .st-key-new_chat button { background: var(--surface) !important; color: var(--text) !important;
  font-weight: 500; padding: .65rem 1.1rem; margin-bottom: .2rem; }
[data-testid="stSidebar"] .st-key-new_chat button:hover { background: var(--strong) !important; }
[class*="st-key-chat_"] button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
[data-testid="stSidebar"] [class*="st-key-pin_"] button, [data-testid="stSidebar"] [class*="st-key-del_"] button {
  opacity: .35; padding: .5rem 0; min-width: 0; }
[data-testid="stSidebar"] [class*="st-key-pin_"] button > div, [data-testid="stSidebar"] [class*="st-key-del_"] button > div {
  justify-content: center !important; text-align: center !important; }
[data-testid="stSidebar"] [class*="st-key-pin_"] button:hover, [data-testid="stSidebar"] [class*="st-key-del_"] button:hover { opacity: 1; }
[data-testid="stSidebar"] [class*="st-key-del_"] button:hover { background: rgba(255,107,139,.15) !important; }
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] { background: var(--hover) !important; border: 1px solid transparent !important; }

/* Pop-ups, text boxes and dropdowns */
[data-testid="stPopoverBody"] { background: var(--panel) !important; border: 1px solid var(--border) !important; border-radius: 18px !important; }
:is([data-testid="stPopoverBody"]) :is(h1, h2, h3, p, label, li, span) { color: var(--text) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
[data-testid="stTextInputRootElement"], [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
[data-testid="stTextAreaRootElement"] { background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; }
[data-testid="stTextInputRootElement"]:focus-within { border-color: var(--accent) !important; }
[data-testid="stTextInputField"], [data-testid="stSelectbox"] input, [data-baseweb="input"] input,
[data-testid="stTextArea"] textarea { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; background: transparent !important; }
[data-testid="stTextInputField"]::placeholder, [data-testid="stTextArea"] textarea::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; opacity: 1; }
[data-testid="stSelectbox"] [role="group"] * { color: var(--text) !important; }
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul { background: var(--panel) !important; border-radius: 12px; }
[role="option"], [data-baseweb="popover"] li { color: var(--text) !important; background: transparent !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: var(--active) !important; }
[data-testid="stAlert"], [data-testid="stAlertContainer"] { border-radius: 14px; border: 1px solid var(--border); background: var(--surface) !important; color: var(--text) !important; }
[data-testid="stForm"] { border: 0 !important; padding: 0 !important; }

::-webkit-scrollbar { width: 10px; }
::-webkit-scrollbar-thumb { background: var(--strong); border-radius: 10px; }
::-webkit-scrollbar-track { background: transparent; }

@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes shimmer { to { background-position: -250% center; } }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
@keyframes spin { to { transform: rotate(360deg); } }

/* Phone layout */
@media (max-width: 640px) {
  .block-container { padding: 1rem 1rem 8rem 1rem; }
  .welcome { margin-top: 2rem; }
  .stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button { min-height: 44px; }
  [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"], [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
    flex-direction: row !important; flex-wrap: wrap !important; gap: .4rem !important; }
  [data-testid="stChatMessage"] [data-testid="stColumn"] { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
  [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; }
  [data-testid="stSidebar"] [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; }
  [data-testid="stSidebar"] [data-testid="stColumn"]:first-child { flex: 1 1 0 !important; }
  [data-testid="stSidebar"] [data-testid="stColumn"]:not(:first-child) { flex: 0 0 auto !important; width: 2.6rem !important; }
}
.st-key-prefs_writer { position: absolute; width: 0; height: 0; overflow: hidden; opacity: 0; pointer-events: none; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


def full_css(name):
    t = dict(THEMES[name])
    scheme = t.pop("scheme")
    for g, base in (("g1", "accent"), ("g2", "accent2"), ("g3", "accent3")):
        t.setdefault(g, t[base])  # gradient colors default to the accents
    rgb = ", ".join(str(int(t["accent"][i:i + 2], 16)) for i in (1, 3, 5))
    colors = "".join(f"--{k}:{v};" for k, v in t.items()) + f"--accent-rgb:{rgb};"
    return f"<style>:root{{color-scheme:{scheme};{colors}}}</style>" + CSS


# ==========================================================================
# AI client
# ==========================================================================


def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


api_key = get_api_key()
sdk_missing = False
client = None
if api_key:
    try:
        from google import genai
        from google.genai import types

        @st.cache_resource
        def get_client(key):
            return genai.Client(api_key=key)  # created once, reused for every message

        client = get_client(api_key)
    except ImportError:  # the package isn't installed: run offline instead of crashing
        sdk_missing = True

# ==========================================================================
# Settings that are remembered in this browser (cookies)
# ==========================================================================

st.session_state.setdefault("style", "Balanced")
st.session_state.setdefault("speed", "Normal")
st.session_state.setdefault("theme", DEFAULT_THEME)
st.session_state.setdefault("about_me", "")
st.session_state.setdefault("user_name", "")
st.session_state.setdefault("use_search", False)
if st.session_state.theme not in THEMES:
    st.session_state.theme = DEFAULT_THEME

PREF_COOKIE = "orbit_p"      # orbit_p0, orbit_p1, ... (a cookie holds ~4 KB, so long settings are split)
PREF_CHUNK, PREF_MAX = 1800, 5400


def personas():
    """Built-in personalities plus the ones you created in this session."""
    return {**PERSONAS, **st.session_state.get("custom_personas", {})}


def add_custom_persona(name, icon, prompt):
    """Add your own personality. Returns its name, or None if it isn't valid."""
    name = " ".join((name or "").split())[:24]
    icon = (icon or "").strip()[:4] or "✨"
    prompt = (prompt or "").strip()[:600]
    custom = st.session_state.setdefault("custom_personas", {})
    if not name or not prompt or name in personas() or len(custom) >= MAX_CUSTOM_PERSONAS:
        return None
    custom[name] = {"icon": icon, "prompt": prompt}
    return name


def read_pref_cookies():
    """Saved text, "" if none yet, or None if cookies can't be read."""
    try:
        cookies = st.context.cookies
    except Exception:
        return None
    parts = []
    while f"{PREF_COOKIE}{len(parts)}" in cookies and len(parts) < 6:
        value = cookies[f"{PREF_COOKIE}{len(parts)}"]
        if not isinstance(value, str):
            return None
        parts.append(value)
    return "".join(parts)


def decode_prefs(text):
    try:
        data = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
        data = zlib.decompressobj().decompress(data, 100000)  # size-capped
        out = json.loads(data.decode("utf-8"))
        return out if isinstance(out, dict) and out.get("v") == 1 else {}
    except Exception:
        return {}


def encode_prefs(prefs):
    raw = json.dumps(prefs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode().rstrip("=")


def apply_prefs(d):
    """Put saved settings into the session, checking every value."""
    ss = st.session_state
    if d.get("theme") in THEMES:
        ss.theme = d["theme"]
    if d.get("style") in STYLES:
        ss.style = d["style"]
    if d.get("speed") in SPEEDS:
        ss.speed = d["speed"]
    if isinstance(d.get("search"), bool):
        ss.use_search = d["search"]
    if isinstance(d.get("about"), str):
        ss.about_me = d["about"][:MAX_ABOUT]
    if isinstance(d.get("name"), str):
        ss.user_name = d["name"][:MAX_NAME]
    if isinstance(d.get("personas"), dict):
        for pname, p in list(d["personas"].items())[:MAX_CUSTOM_PERSONAS]:
            if isinstance(pname, str) and isinstance(p, dict):
                add_custom_persona(pname, str(p.get("icon", "")), str(p.get("prompt", "")))
    if d.get("persona") in personas():
        ss.pref_persona = d["persona"]
    if d.get("model") in MODELS:
        ss.pref_model = d["model"]


def reset_prefs():
    ss = st.session_state
    ss.update(theme=DEFAULT_THEME, style="Balanced", speed="Normal", use_search=False, about_me="", user_name="")
    for k in ("custom_personas", "pref_persona", "pref_model"):
        ss.pop(k, None)


# ==========================================================================
# Chats: kept in memory for this browser session only
# ==========================================================================


def short(text, n=26):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def cancel_pending(c):
    """Stop any reply still being written in chat c (used when it is deleted or cleared)."""
    for m in c["messages"]:
        if m.get("pending"):
            m["cancel"] = True


def new_chat():
    chats = st.session_state.chats
    cur = chats.get(st.session_state.get("current"))  # new chats inherit the current persona + model
    st.session_state.next_id += 1
    cid = st.session_state.next_id
    chats[cid] = {
        "title": DEFAULT_TITLE,
        "auto_title": True,           # False once the user renames it
        "messages": [dict(GREETING_MSG)],
        "bot": ChatBot(),             # offline bot memory, one per chat
        "pinned": False,
        "persona": cur["persona"] if cur else st.session_state.get("pref_persona", DEFAULT_PERSONA),
        "model": cur["model"] if cur else st.session_state.get("pref_model", DEFAULT_MODEL),
        "editing": False,
        "tips": random.sample(SUGGESTION_POOL, 4),
    }
    st.session_state.current = cid
    while len(chats) > MAX_CHATS:      # drop the oldest chat that isn't pinned
        victims = [k for k, v in chats.items() if k != cid and not v["pinned"]]
        if not victims:
            break
        cancel_pending(chats[victims[0]])
        del chats[victims[0]]


def reset_chats():
    for c in st.session_state.get("chats", {}).values():
        cancel_pending(c)
    st.session_state.chats = {}
    st.session_state.next_id = 0
    new_chat()


def chat_markdown(c):
    lines = [f"# {c['title']}", ""]
    for m in c["messages"][1:]:
        lines.append(f"**{'You' if m['role'] == 'user' else 'Orbit'}:** {m['content']}")
        if m.get("file"):
            lines.append(f"*(attached: {m['file']['name']})*")
        if m.get("rating"):
            lines.append("*(rated 👍)*" if m["rating"] == "up" else "*(rated 👎)*")
        lines.append("")
    return "\n".join(lines)


def read_upload(f):
    data = f.getvalue()
    if len(data) > MAX_FILE_BYTES:
        st.toast("That file is over 10 MB, so it wasn't attached.", icon="⚠️")
        return None
    ext = f.name.rsplit(".", 1)[-1].lower()
    return {"name": f.name, "mime": MIME_BY_EXT.get(ext) or f.type or "application/octet-stream", "data": data}


def estimate_tokens(msgs):
    return sum(len(m["content"]) // 4 for m in msgs[1:])  # rough: ~4 characters per token


def backup_json():
    """Everything worth keeping, as text (attached files are not included)."""
    chats = []
    for c in st.session_state.chats.values():
        msgs = []
        for m in c["messages"]:
            item = {"role": m["role"], "content": m["content"]}
            for key in ("note", "rating"):
                if m.get(key):
                    item[key] = m[key]
            if m.get("file"):
                item["file_name"] = m["file"]["name"]
            msgs.append(item)
        chats.append({"title": c["title"], "pinned": c["pinned"], "persona": c["persona"],
                      "model": c["model"], "messages": msgs})
    return json.dumps({"app": "orbit-ai", "version": 1, "about_me": st.session_state.get("about_me", ""),
                       "custom_personas": st.session_state.get("custom_personas", {}), "chats": chats},
                      ensure_ascii=False, indent=1)


def restore_backup(raw):
    """Add the chats from a backup file. Returns how many were added."""
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict) or data.get("app") not in ("orbit-ai", "nova-ai") or not isinstance(data.get("chats"), list):
        raise ValueError("That doesn't look like an Orbit AI backup file.")
    if isinstance(data.get("custom_personas"), dict):
        for pname, p in list(data["custom_personas"].items())[:MAX_CUSTOM_PERSONAS]:
            if isinstance(pname, str) and isinstance(p, dict):
                add_custom_persona(pname, str(p.get("icon", "")), str(p.get("prompt", "")))
    added = 0
    for c in data["chats"][:MAX_CHATS]:
        if not isinstance(c, dict) or not isinstance(c.get("messages"), list):
            continue
        msgs = []
        for m in c["messages"][:500]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                item = {"role": m["role"], "content": m["content"][:20000]}
                if isinstance(m.get("note"), str):
                    item["note"] = m["note"][:300]
                if m.get("rating") in ("up", "down"):
                    item["rating"] = m["rating"]
                if isinstance(m.get("file_name"), str):
                    item["file"] = {"name": m["file_name"][:100], "mime": "text/plain"}  # name only
                msgs.append(item)
        if not msgs:
            continue
        if msgs[0]["role"] != "assistant" or msgs[0]["content"] != GREETING:
            msgs.insert(0, dict(GREETING_MSG))
        new_chat()
        ch = st.session_state.chats[st.session_state.current]
        pn, mn = c.get("persona"), c.get("model")
        ch.update(title=short(str(c.get("title") or DEFAULT_TITLE), 40), auto_title=False,
                  pinned=bool(c.get("pinned")), messages=msgs,
                  persona=pn if pn in personas() else DEFAULT_PERSONA,
                  model=mn if mn in MODELS else DEFAULT_MODEL)
        added += 1
    return added


# ==========================================================================
# Start-up
# ==========================================================================

if "prefs_loaded" not in st.session_state:  # once per visit, before any widget exists
    st.session_state.prefs_loaded = True
    _saved = read_pref_cookies()
    st.session_state.prefs_ok = _saved is not None
    if _saved:
        apply_prefs(decode_prefs(_saved))
if st.session_state.pop("_reset_prefs", False):
    reset_prefs()
    for _c in st.session_state.get("chats", {}).values():
        _c["persona"], _c["model"] = DEFAULT_PERSONA, DEFAULT_MODEL

if "chats" not in st.session_state:
    reset_chats()

st.markdown(full_css(st.session_state.theme), unsafe_allow_html=True)

chat = st.session_state.chats[st.session_state.current]
messages = chat["messages"]
cid = st.session_state.current
if chat["persona"] not in personas():  # e.g. a personality you removed
    chat["persona"] = DEFAULT_PERSONA
chat_busy = any(m.get("pending") for m in messages)  # a reply is being written in THIS chat

# Read the input first: the chat gets its title from the first message before the sidebar is drawn.
typed = st.chat_input("Ask Orbit anything", accept_file=bool(client), file_type=FILE_TYPES, disabled=chat_busy)
prompt, upload = None, None
if typed:
    text = (getattr(typed, "text", typed) or "").strip()
    files = getattr(typed, "files", None) or []
    upload = read_upload(files[0]) if files else None
    prompt = text or ("Please look at the attached file." if upload else None)
elif "queued" in st.session_state:
    queued = st.session_state.pop("queued")
    prompt, upload = queued["text"], queued.get("file")
if prompt and chat_busy:  # one reply at a time per chat (other chats are free)
    st.toast("Hold on, this chat is still answering. Press Stop or wait.", icon="⏳")
    prompt, upload = None, None
if prompt and chat["title"] == DEFAULT_TITLE:
    chat["title"] = short(prompt)

# ==========================================================================
# Sidebar
# ==========================================================================

with st.sidebar:
    st.markdown('<div class="side-title"><span class="logo">✦</span> Orbit</div>', unsafe_allow_html=True)
    if st.button("✏️ New chat", key="new_chat"):
        if len(messages) > 1:  # don't pile up empty chats
            new_chat()
        st.rerun()

    st.markdown('<div class="chats-label">Recents</div>', unsafe_allow_html=True)
    query = st.text_input("Search chats", key="chat_search", placeholder="🔍 Search chats, then press Enter",
                          label_visibility="collapsed").strip().lower()

    def chat_row(row_id):
        c = st.session_state.chats[row_id]
        row = st.columns([5, 1, 1], gap="small")
        icon = "⏳" if any(m.get("pending") for m in c["messages"]) else "💬"
        if row[0].button(f"{icon} {c['title']}", key=f"chat_{row_id}",
                         type="primary" if row_id == st.session_state.current else "secondary"):
            st.session_state.current = row_id
            st.rerun()
        if row[1].button("⭐" if c["pinned"] else "📌", key=f"pin_{row_id}"):
            c["pinned"] = not c["pinned"]
            st.rerun()
        if row[2].button("🗑", key=f"del_{row_id}"):
            cancel_pending(c)
            del st.session_state.chats[row_id]
            if not st.session_state.chats:
                new_chat()
            elif st.session_state.current == row_id:
                st.session_state.current = next(reversed(st.session_state.chats))
            st.rerun()

    matches = [i for i in reversed(list(st.session_state.chats))  # newest first
               if not query or query in st.session_state.chats[i]["title"].lower()
               or any(query in m["content"].lower() for m in st.session_state.chats[i]["messages"])]
    pinned_ids = [i for i in matches if st.session_state.chats[i]["pinned"]]
    other_ids = [i for i in matches if not st.session_state.chats[i]["pinned"]]
    if pinned_ids:
        st.markdown('<div class="pinned-label">Pinned</div>', unsafe_allow_html=True)
        for i in pinned_ids:
            chat_row(i)
        if other_ids:
            st.markdown('<div class="pinned-label">All chats</div>', unsafe_allow_html=True)
    for i in other_ids:
        chat_row(i)
    if query and not matches:
        st.caption("No chats match your search.")

    st.markdown('<div class="chats-label">Tools</div>', unsafe_allow_html=True)
    with st.popover("🎭 Personality & model"):
        st.caption("These apply to this chat only.")
        allp = personas()
        just_made = st.session_state.pop("_set_persona", None)  # a personality was just created
        if just_made in allp:
            chat["persona"] = just_made
            st.session_state[f"persona_{cid}"] = just_made
        if st.session_state.get(f"persona_{cid}") not in allp:
            st.session_state.pop(f"persona_{cid}", None)
        chat["persona"] = st.selectbox("Personality", list(allp), key=f"persona_{cid}",
                                       index=list(allp).index(chat["persona"]),
                                       format_func=lambda p: f"{allp[p]['icon']}  {p}")
        chat["model"] = st.selectbox("Gemini model", list(MODELS), key=f"model_{cid}",
                                     index=list(MODELS).index(chat["model"]))
        with st.expander("➕ Create your own personality"):
            n = st.session_state.get("persona_form", 0)
            p_name = st.text_input("Name", max_chars=24, key=f"pf_name_{n}")
            p_icon = st.text_input("Icon (one emoji)", value="✨", max_chars=4, key=f"pf_icon_{n}")
            p_text = st.text_area("How should it behave?", max_chars=600, key=f"pf_text_{n}",
                                  placeholder="e.g. You are a cheerful pirate who explains things simply.")
            if st.button("Add personality", key="pf_add"):
                added_name = add_custom_persona(p_name, p_icon, p_text)
                if added_name:
                    st.session_state._set_persona = added_name
                    st.session_state.persona_form = n + 1
                    st.rerun()
                else:
                    st.warning("Give it a new name and some instructions (up to 8 custom ones).")
        if chat["persona"] in st.session_state.get("custom_personas", {}):
            if st.button("🗑 Remove this personality", key="pf_remove"):
                del st.session_state.custom_personas[chat["persona"]]
                st.session_state.pop(f"persona_{cid}", None)
                chat["persona"] = DEFAULT_PERSONA
                st.rerun()

    with st.popover("🎤 Voice message"):
        if client is None:
            st.caption("Voice messages need the Gemini API key.")
        else:
            mic_n = st.session_state.get("mic_n", 0)
            audio = st.audio_input("Record a message, then send it", key=f"mic_{mic_n}")
            if audio is not None and st.button("Send voice message", key="send_voice"):
                data = audio.getvalue()
                if len(data) > MAX_FILE_BYTES:
                    st.toast("That recording is too long.", icon="⚠️")
                else:
                    st.session_state.queued = {"text": "🎤 Voice message", "file": {
                        "name": "voice-message.wav", "mime": "audio/wav", "data": data}}
                    st.session_state.mic_n = mic_n + 1
                    st.rerun()

    with st.popover("✏️ Rename chat"):
        new_name = st.text_input("Chat name", value=chat["title"], max_chars=40, key=f"rename_{cid}")
        if st.button("Save name", key="save_name"):
            chat["title"] = short(new_name, 40) or DEFAULT_TITLE
            chat["auto_title"] = False
            st.rerun()

    slug = re.sub(r"[^a-z0-9]+", "-", chat["title"].lower()).strip("-") or "chat"
    st.download_button("📥 Export chat", data=chat_markdown(chat), file_name=f"orbit-{slug}.md",
                       mime="text/markdown", key="export", disabled=len(messages) < 2)

    with st.popover("💾 Backup & restore"):
        st.caption("Chats aren't stored online. Download a backup to keep them all, "
                   "and load it here later. (Attached files aren't included.)")
        st.download_button("⬇️ Download all chats", data=backup_json(), file_name="orbit-backup.json",
                           mime="application/json", key="backup_dl")
        restore_n = st.session_state.get("restore_n", 0)
        backup_file = st.file_uploader("Restore from a backup", type=["json"], key=f"restore_{restore_n}")
        if backup_file is not None and st.button("Load these chats", key="restore_go"):
            try:
                if backup_file.size > 5 * 1024 * 1024:
                    raise ValueError("That file is too big to be a backup.")
                count = restore_backup(backup_file.getvalue().decode("utf-8", "replace"))
                st.session_state.restore_n = restore_n + 1
                st.toast(f"Loaded {count} chat{'s' if count != 1 else ''}.", icon="✅")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    if st.button("🧹 Clear this chat", key="clear_chat", disabled=len(messages) < 2):
        cancel_pending(chat)
        chat.update(title=DEFAULT_TITLE, auto_title=True, messages=[dict(GREETING_MSG)],
                    bot=ChatBot(), editing=False)
        st.rerun()

    with st.popover("🗑 Delete all chats"):
        st.markdown("This permanently deletes **every** chat in this session.")
        if st.button("Yes, delete everything", key="confirm_delete_all"):
            reset_chats()
            st.rerun()

    st.caption(f"{len(messages) - 1} messages · ~{estimate_tokens(messages)} tokens in this chat")

    st.markdown('<div class="chats-label">Preferences</div>', unsafe_allow_html=True)
    with st.popover("⚙️ Settings"):
        st.selectbox("Color theme", list(THEMES), key="theme")
        st.selectbox("Reply style", list(STYLES), key="style")
        st.select_slider("Typing speed", options=list(SPEEDS), key="speed")
        st.text_input("Your name", key="user_name", max_chars=MAX_NAME, placeholder="Shown in the greeting")
        st.text_area("About you (Orbit remembers this in every chat)", key="about_me", max_chars=MAX_ABOUT, height=100,
                     placeholder="e.g. I'm in 9th grade and I love space.")
        st.toggle("🌐 Search the web", key="use_search", disabled=client is None,
                  help="Lets Gemini use Google Search for current information and show its sources.")
        if st.session_state.get("prefs_ok"):
            st.caption("Your settings, personalities and 'About you' are remembered in this browser.")
            if st.session_state.get("prefs_too_big"):
                st.warning("That's more than this browser can remember. Shorten your personalities or 'About you'.")
            if st.button("↺ Reset all settings", key="reset_prefs"):
                st.session_state._reset_prefs = True
                st.rerun()

    with st.popover("ℹ️ About"):
        st.markdown(
            "**Orbit AI**: a chatbot powered by Google's Gemini models"
            + ("." if client else " (currently in offline mode with a simple rule-based bot).")
            + "\n\n- Type `12 * (3 + 4)` for instant math\n"
            "- Attach an image, PDF or text file with the **+** in the message box\n"
            "- 🎤 sends a voice message; 🔊 reads the latest reply aloud\n"
            "- 📌 pins a chat; 🔁 regenerates and ✏️ edits your last message\n"
            "- Chats aren't stored online: use **Backup & restore** to keep them all\n"
            "- Turn on **Search the web** in Settings for current news and prices"
        )

# ==========================================================================
# Header and welcome screen
# ==========================================================================

def safe_avatar(icon):
    """Streamlit only accepts real emoji as avatars; anything else would crash the page."""
    try:
        from streamlit.string_util import is_emoji
        return icon if is_emoji(icon) else "✨"
    except Exception:
        return icon


persona = personas()[chat["persona"]]
AVATARS = {"user": USER_AVATAR, "assistant": safe_avatar(persona["icon"])}


def greeting_text():
    try:
        import zoneinfo
        hour = datetime.datetime.now(zoneinfo.ZoneInfo(st.context.timezone)).hour
        word = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
    except Exception:
        word = "Hello"
    name = st.session_state.user_name.strip()
    return f"{word}, {name}" if name else word


if client:
    status_html = f'<span class="dot"></span>{html.escape(persona["icon"])} {html.escape(chat["persona"])} · {html.escape(chat["model"])}'
else:
    status_html = '<span class="dot off"></span>Offline mode · rule-based bot'
st.markdown(f'<div class="topbar"><span class="pill">{status_html}</span></div>', unsafe_allow_html=True)

if sdk_missing:
    st.warning("The `google-genai` package isn't installed, so this is running the simple rule-based bot. "
               "Add a `requirements.txt` file next to this app containing the lines `streamlit` and "
               "`google-genai`, then reboot the app.")
elif client is None:
    st.warning("No API key found, so this is running the simple rule-based bot. "
               "Set GEMINI_API_KEY (environment variable or Streamlit secrets) to enable the AI.")

if len(messages) == 1 and not prompt:
    st.markdown(
        f'<div class="welcome"><div class="spark">✦</div><h1>{html.escape(greeting_text())}</h1>'
        f'<p>How can I help you today?</p></div>', unsafe_allow_html=True)

# ==========================================================================
# Conversation
# ==========================================================================

USER_MARK = '<span class="user-msg"></span>'  # lets CSS style user bubbles


def render_body(msg):
    if msg["role"] == "user":
        st.markdown(USER_MARK, unsafe_allow_html=True)
    st.markdown(msg["content"])  # message text itself is never rendered as raw HTML
    f = msg.get("file")
    if f:
        if f.get("data") and f["mime"].startswith("image/"):
            st.image(f["data"], width=220)
        if f.get("data") and f["mime"].startswith("audio/"):
            st.audio(f["data"], format=f["mime"])
        st.markdown(f'<span class="attach-tag">📎 {html.escape(f["name"])}</span>', unsafe_allow_html=True)
    if msg.get("note"):
        st.markdown(f'<span class="fallback-note">⚡ {html.escape(msg["note"])}</span>', unsafe_allow_html=True)


def truncate_to(i):
    """Drop message i and everything after it."""
    del messages[i:]
    if len(messages) == 1 and chat["auto_title"]:
        chat["title"] = DEFAULT_TITLE


def speak_widget(text):
    """Read-aloud buttons using the browser's own voice (no API needed)."""
    clean = re.sub(r"\*\*Sources:\*\*.*", "", text, flags=re.S)
    clean = re.sub(r"[*_`#>\[\]]+", "", clean)[:4000]
    payload = json.dumps(clean).replace("<", "\\u003c")  # keeps reply text from ever closing the script
    page = (
        """<div style="font-family:sans-serif;display:flex;gap:8px">
        <button id="p" style="padding:6px 12px;border-radius:10px;border:1px solid #556;background:#14183a;color:#eef;cursor:pointer">▶ Read aloud</button>
        <button id="s" style="padding:6px 12px;border-radius:10px;border:1px solid #556;background:#14183a;color:#eef;cursor:pointer">⏹ Stop</button>
        </div><script>
        const t = %s;
        document.getElementById('p').onclick = () => { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(t)); };
        document.getElementById('s').onclick = () => speechSynthesis.cancel();
        </script>""" % payload)
    if hasattr(st, "iframe"):
        st.iframe(page, height=48)
    else:  # older Streamlit
        components.html(page, height=48)


def toolbar(i):
    """Icon row under replies (👍 👎 🔁 📋 🔊), and ✏️ under your last message. Hover for names."""
    msg = messages[i]
    last_user = max((j for j, m in enumerate(messages) if m["role"] == "user"), default=None)
    if msg["role"] == "assistant" and i > 0:
        is_last = i == len(messages) - 1
        n = 5 if is_last else 3
        bar = st.columns([1] * n + [8 - n], gap="small")
        for k, (kind, label, tip) in enumerate((("up", "👍", "Good response"), ("down", "👎", "Bad response"))):
            if bar[k].button(label + (" ✓" if msg.get("rating") == kind else ""), key=f"rate_{kind}_{cid}_{i}", help=tip):
                msg["rating"] = None if msg.get("rating") == kind else kind
                st.rerun()
        if is_last and bar[2].button("🔁", key=f"regen_{cid}_{i}", help="Regenerate"):
            user_msg = messages[i - 1]
            truncate_to(i - 1)
            st.session_state.queued = {"text": user_msg["content"], "file": user_msg.get("file")}
            st.rerun()
        with bar[3 if is_last else 2].popover("📋", help="Copy"):
            st.code(msg["content"], language=None, wrap_lines=True)
        if is_last:
            with bar[4].popover("🔊", help="Read aloud"):
                speak_widget(msg["content"])
    elif msg["role"] == "user" and i == last_user:
        bar = st.columns([1, 9], gap="small")
        if bar[0].button("✏️", key=f"editbtn_{cid}_{i}", help="Edit message"):
            chat["editing"] = True
            st.rerun()


def edit_box(i):
    msg = messages[i]
    new_text = st.text_area("Edit your message", value=msg["content"], key=f"edit_{cid}_{i}",
                            label_visibility="collapsed")
    cols = st.columns([1.6, 1.3, 3], gap="small")
    if cols[0].button("✅ Send edit", key=f"save_edit_{cid}_{i}") and new_text.strip():
        truncate_to(i)
        chat["editing"] = False
        st.session_state.queued = {"text": new_text.strip(), "file": msg.get("file")}
        st.rerun()
    if cols[1].button("✖ Cancel", key=f"cancel_edit_{cid}_{i}"):
        chat["editing"] = False
        st.rerun()


@st.fragment(run_every=0.12)
def live_message(msg, key):
    """Shows a reply while a background thread writes it. Only this little part of the
    page refreshes, so the rest of the app stays usable (and doesn't flicker)."""
    if not msg.get("pending"):
        st.rerun()  # finished: redraw the whole page (buttons, sidebar, title)
        return
    if msg["content"]:
        st.markdown(msg["content"] + " ▌")
    else:
        st.markdown('<span class="thinking"><span class="spin">✦</span><span class="txt">Thinking…</span></span>',
                    unsafe_allow_html=True)
    if st.button("⏹ Stop", key=f"stop_{key}"):
        msg["cancel"] = True


last_user_i = max((j for j, m in enumerate(messages) if m["role"] == "user"), default=None)
for i, msg in enumerate(messages):
    if i == 0 and msg["role"] == "assistant":
        continue  # the greeting lives on the welcome screen instead
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg.get("pending"):
            live_message(msg, f"{cid}_{i}")
        elif chat["editing"] and msg["role"] == "user" and i == last_user_i and not prompt:
            st.markdown(USER_MARK, unsafe_allow_html=True)
            edit_box(i)
        else:
            render_body(msg)
            if not prompt and not chat_busy:  # no buttons while a reply is being written
                toolbar(i)

# Starter cards, shown only before the conversation begins.
if len(messages) == 1 and not prompt:
    cols = st.columns(2)
    for i, tip in enumerate(chat.get("tips") or SUGGESTION_POOL[:4]):
        tip_icon, text = tip if isinstance(tip, (tuple, list)) else ("✨", tip)
        if cols[i % 2].button(f"{tip_icon}  {text}", key=f"sugg{i}"):
            st.session_state.queued = {"text": text, "file": None}
            st.rerun()

# ==========================================================================
# Talking to Gemini (runs in a background thread so you can switch chats)
# ==========================================================================


def is_busy(exc):
    s = str(exc)
    return any(code in s for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))


def finish_reason(chunk):
    try:
        return chunk.candidates[0].finish_reason
    except Exception:
        return None


def block_reason(chunk):
    try:
        return chunk.prompt_feedback.block_reason
    except Exception:
        return None


def build_request():
    """Collect everything the AI call needs. Runs in the page; the background thread
    only gets this plain copy (it can't touch the page)."""
    history = []
    for m in messages:
        if m.get("error"):  # a failed reply: drop it and the question it belonged to
            if history and history[-1]["role"] == "user":
                history.pop()
            continue
        if m["content"]:
            history.append(m)
    history = history[-HISTORY_LIMIT:]
    while history and history[0]["role"] != "user":  # must start with a user message
        history = history[1:]
    f = messages[-1].get("file")  # the file goes with your newest message
    search = bool(st.session_state.use_search)
    system = personas()[chat["persona"]]["prompt"] + " " + STYLES[st.session_state.style]
    name = st.session_state.user_name.strip()
    if name:
        system += f" The user's name is {name}."
    about = st.session_state.about_me.strip()[:MAX_ABOUT]
    if about:
        system += " Here is what the user told you about themselves: " + about
    system += (" You can search the web. Use it for anything current, and answer from what you find."
               if search else NO_LIVE_DATA_NOTE)
    if f and f.get("mime", "").startswith("audio/"):
        system += " The user's newest message includes an audio recording. Listen to it and reply to what they say."
    return {"history": [(m["role"], m["content"]) for m in history], "file": f, "system": system,
            "search": search, "chosen": MODELS[chat["model"]]}


def gemini_reply_stream(req, info):
    """Yield the reply text piece by piece. Retries with a short wait when a model is
    busy, then falls back to the other models. If a model returns no text at all, it
    explains why (blocked prompt) or retries (transient) instead of showing a blank reply.
    Runs in a background thread, so no st.* calls in here."""
    contents = [
        types.Content(role="user" if role == "user" else "model", parts=[types.Part(text=text)])
        for role, text in req["history"]
    ]
    f = req["file"]
    if f and f.get("data") and contents and contents[-1].role == "user":
        contents[-1].parts.append(types.Part.from_bytes(data=f["data"], mime_type=f["mime"]))

    search, system, chosen = req["search"], req["system"], req["chosen"]
    order = [chosen] + [m for m in MODEL_ORDER if m != chosen]
    sources = {}

    def collect_sources(chunk):
        try:
            for g in chunk.candidates[0].grounding_metadata.grounding_chunks or []:
                uri = g.web.uri or ""
                if uri.startswith(("http://", "https://")):
                    sources.setdefault(uri, re.sub(r"[\[\]()]", "", g.web.title or uri)[:60])
        except Exception:
            pass

    def open_stream(model, fast, use_search):
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=MAX_TOKENS,
            tools=[types.Tool(google_search=types.GoogleSearch())] if use_search else None,
            # Minimal "thinking" gives much quicker first words for a chat app.
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL") if fast else None,
        )
        return client.models.generate_content_stream(model=model, contents=contents, config=config)

    last_error = None
    for model in order:
        fast, attempt = True, 0
        while attempt < RETRIES:
            try:
                stream = iter(open_stream(model, fast, search))
                first = next(stream, None)  # surfaces errors before any text is shown
            except Exception as exc:
                if is_busy(exc):
                    last_error = exc
                    attempt += 1
                    if attempt < RETRIES:
                        time.sleep(2 ** (attempt - 1))  # 1s, 2s
                    continue
                if fast:  # this model may not accept the thinking setting
                    fast = False
                    continue
                if search:  # web search may not be available on this key or model
                    search = False
                    info["no_search"] = True
                    continue
                raise

            got_text, finish, block = False, None, None
            for chunk in itertools.chain([] if first is None else [first], stream):
                if chunk.text:
                    got_text = True
                    info["used"] = model
                    yield chunk.text
                collect_sources(chunk)
                finish = finish_reason(chunk) or finish
                block = block_reason(chunk) or block

            if got_text:
                if sources:
                    yield "\n\n**Sources:** " + ", ".join(f"[{t}]({u})" for u, t in list(sources.items())[:5])
                if finish and "MAX_TOKENS" in str(finish):  # say so instead of silently stopping
                    yield "\n\n*(Reply was cut off at the length limit. Ask me to continue.)*"
                return

            reason = str(block or finish or "")
            if block or any(k in reason for k in ("SAFETY", "PROHIBITED", "RECITATION", "BLOCKLIST")):
                info["error"] = True
                yield f"*Gemini didn't return an answer ({reason}). Try rephrasing.*"
                return
            last_error = RuntimeError(f"empty reply (finish={finish or 'none'})")
            attempt += 1  # nothing explains it: treat as transient, retry then fall back
    raise last_error or RuntimeError("No model is available right now.")


def smooth(pieces, speed):
    """Re-slice text into small pieces with a short pause, so it types out evenly
    even when the API sends big chunks at once."""
    base_step, delay = speed
    for piece in pieces:
        n = len(piece)
        step = max(base_step, n // 60)  # very long chunks speed up so we never lag behind
        for i in range(0, n, step):
            yield piece[i:i + step]
            if delay:
                time.sleep(delay)


def name_chat(c, first_message, temp_title):
    """Background thread: ask the lightest model for a short title, like Claude does.
    Until it answers (or if it can't), the chat keeps the start of your message as its name."""
    ask = ("Write a short title for a chat that starts with the message below. Use 2 to 5 words, "
           "sentence case, no quotes, no ending punctuation. Reply with the title only.\n\nMessage:\n"
           + first_message[:500])
    for thinking in (types.ThinkingConfig(thinking_level="MINIMAL"), None):
        try:
            result = client.models.generate_content(
                model=MODEL_ORDER[-1], contents=ask,
                config=types.GenerateContentConfig(max_output_tokens=30, thinking_config=thinking))
            title = (result.text or "").strip().split("\n")[0]
            title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)  # [text](link) -> text
            title = re.sub(r"[\[\]()*_`~<>#]", "", title).strip(" .\"'")[:40]
            if title and c["auto_title"] and c["title"] == temp_title:  # not renamed or replaced meanwhile
                c["title"] = title
            return
        except Exception:
            continue


def write_reply(msg, pieces, speed, info, model_label):
    """Background thread: types the reply into `msg` bit by bit. Because it lives on its
    own, you can switch to another chat and this one keeps going."""
    text = ""
    try:
        for piece in smooth(pieces, speed):
            if msg.get("cancel"):
                break
            text += piece
            msg["content"] = text
        if msg.get("cancel"):
            if hasattr(pieces, "close"):
                pieces.close()
            msg["content"] = text or "*(Stopped.)*"
            if not text:
                msg["error"] = True
        elif not text:
            msg["content"] = "Sorry, I got an empty reply. Please try again."
            msg["error"] = True
    except Exception as exc:  # bad key, rate limit, network, etc.
        error = f"Sorry, I couldn't reach the AI right now ({type(exc).__name__}: {str(exc)[:200]})"
        msg["content"] = (text + "\n\n" if text else "") + error
        msg["error"] = True
    if info.get("error"):
        msg["error"] = True  # e.g. blocked prompts: never sent back to the model as history
    notes = []
    used = info.get("used")
    if used and used != MODELS[model_label]:
        notes.append(f"{model_label} was busy or rate-limited, so {MODEL_LABEL.get(used, used)} answered instead.")
    if info.get("no_search"):
        notes.append("Web search wasn't available, so I answered without it.")
    if notes:
        msg["note"] = " ".join(notes)
    msg["pending"] = False  # last: tells the page the reply is complete


if prompt:
    chat["editing"] = False
    user_msg = {"role": "user", "content": prompt}
    if upload:
        for m in messages:  # keep file bytes only for the newest attachment
            if m.get("file"):
                m["file"] = {"name": m["file"]["name"], "mime": m["file"]["mime"]}
        user_msg["file"] = upload
    messages.append(user_msg)

    info = {}
    math_answer = try_math(prompt)  # instant and exact, no API call
    if math_answer is not None:
        pieces = [math_answer]
    elif client is None:
        pieces = [chat["bot"].reply(prompt)]
    else:
        pieces = gemini_reply_stream(build_request(), info)
    reply = {"role": "assistant", "content": "", "pending": True}
    messages.append(reply)
    threading.Thread(target=write_reply, daemon=True,
                     args=(reply, pieces, SPEEDS[st.session_state.speed], info, chat["model"])).start()
    if client and math_answer is None and chat["auto_title"] and sum(m["role"] == "user" for m in messages) == 1:
        threading.Thread(target=name_chat, daemon=True, args=(chat, prompt, chat["title"])).start()
    st.rerun()  # redraw: the reply now shows up and keeps filling in


@st.fragment(run_every=0.5)
def watch_background_replies(seen):
    """Replies keep being written in chats you've switched away from. When one finishes
    (or is stopped), redraw the page so its ⏳ disappears."""
    now = {id(m) for c in st.session_state.chats.values() for m in c["messages"] if m.get("pending")}
    if now != seen:
        st.rerun()


_pending_now = {id(m) for c in st.session_state.chats.values() for m in c["messages"] if m.get("pending")}
if _pending_now:
    watch_background_replies(_pending_now)


def save_prefs_in_browser():
    """Writes the settings into cookies using a tiny hidden page. It is drawn on every run
    with the same content, so the browser only runs it when something actually changed."""
    if not st.session_state.get("prefs_ok"):
        return
    ss = st.session_state
    encoded = encode_prefs({"v": 1, "theme": ss.theme, "style": ss.style, "speed": ss.speed,
                            "search": bool(ss.use_search), "about": ss.about_me, "name": ss.user_name,
                            "personas": ss.get("custom_personas", {}),
                            "persona": chat["persona"], "model": chat["model"]})
    ss.prefs_too_big = len(encoded) > PREF_MAX
    if ss.prefs_too_big:
        return
    chunks = [encoded[i:i + PREF_CHUNK] for i in range(0, len(encoded), PREF_CHUNK)]
    page = """<script>
    const chunks = %s;
    try {
      const doc = window.parent.document;
      const secure = window.parent.location.protocol === "https:" ? "; Secure" : "";
      for (let i = 0; i < 6; i++) {
        const base = "orbit_p" + i + "=";
        doc.cookie = i < chunks.length
          ? base + chunks[i] + "; max-age=31536000; path=/; SameSite=Lax" + secure
          : base + "; max-age=0; path=/";
      }
    } catch (e) {}
    </script>""" % json.dumps(chunks)
    with st.container(key="prefs_writer"):
        if hasattr(st, "iframe"):
            st.iframe(page, height=1)
        else:
            components.html(page, height=1)


save_prefs_in_browser()
