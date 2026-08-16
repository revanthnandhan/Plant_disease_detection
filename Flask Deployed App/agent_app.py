"""
LeafLens Agent — Streamlit UI  (run with:  streamlit run agent_app.py)
======================================================================

A COMPLETELY STANDALONE chat interface for the agentic layer. It does not import
or touch the Flask app in any way — it only talks to `agent.LeafLensAgent`, which
in turn reuses the existing CNN classifier and knowledge base.

Features:
  - Chat interface with conversation bubbles + full history
  - Leaf-image upload  +  city input field
  - Real-time tool status ("🔍 Detecting disease...", "🌤️ Checking weather...")
  - Final action plan rendered in a formatted box, with Foundry IQ citations
"""

import os
import sys
import uuid
from pathlib import Path

# torch + Streamlit's hot-reloader can clash on Windows; importing leaflens sets
# KMP_DUPLICATE_LIB_OK, and .streamlit/config.toml disables the file watcher.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent import LeafLensAgent  # noqa: E402  (after sys.path setup)

UPLOAD_DIR = BASE_DIR / "agent_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="LeafLens Agent", page_icon="🌿", layout="centered")

# ---- a little theming for the action-plan box --------------------------------
st.markdown(
    """
    <style>
      .plan-box {
        background: #f4f8f0; border: 1px solid #cfe0bd; border-left: 5px solid #4a7c3f;
        border-radius: 10px; padding: 18px 20px; white-space: pre-wrap;
        font-size: 0.95rem; line-height: 1.5;
      }
      .tool-line { color:#4a7c3f; font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---- the agent is heavy (loads the CNN once); cache it across reruns ----------
@st.cache_resource(show_spinner="Loading LeafLens agent (CNN model + services)...")
def get_agent():
    return LeafLensAgent()


agent = get_agent()
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{role, content, image?}]

# ============================ SIDEBAR ==========================================
with st.sidebar:
    st.title("🌿 LeafLens Agent")
    st.caption("An agentic farming assistant built on the LeafLens app.")

    st.subheader("1. Leaf photo")
    uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png", "webp"])

    st.subheader("2. Your city")
    city = st.text_input("City (for spray-timing weather)", placeholder="e.g. Hyderabad")

    st.divider()
    st.subheader("Integrations")
    for label, ok in agent.integration_status().items():
        st.write(("✅ " if ok else "⚪ ") + label)
    st.caption("⚪ = key not set in .env; the agent still runs and degrades gracefully.")

    st.divider()
    if st.button("🔄 Reset conversation", use_container_width=True):
        agent.reset()
        st.session_state.messages = []
        st.rerun()

# ============================ MAIN CHAT ========================================
st.title("Chat with LeafLens Agent")
st.caption("Upload a leaf, enter your city, then ask me to diagnose and plan treatment.")

# Replay the stored conversation.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("image"):
            st.image(msg["image"], width=220)
        st.markdown(msg["content"])

prompt = st.chat_input("e.g. 'Diagnose this leaf and give me a treatment plan'")

if prompt:
    # Persist the uploaded image to a real path the classifier can open.
    image_path = None
    if uploaded is not None:
        image_path = str(UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{uploaded.name}")
        with open(image_path, "wb") as f:
            f.write(uploaded.getbuffer())

    # --- user bubble ---
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "image": image_path}
    )
    with st.chat_message("user"):
        if image_path:
            st.image(image_path, width=220)
        st.markdown(prompt)

    # --- assistant bubble: stream the ReAct loop live ---
    with st.chat_message("assistant"):
        plan_text, final_text = None, ""
        for event in agent.run_turn(prompt, image_path=image_path, city=city or None):
            etype = event["type"]

            if etype == "status":
                st.markdown(f"<div class='tool-line'>{event['message']}</div>",
                            unsafe_allow_html=True)

            elif etype == "tool_result":
                with st.expander(f"🔧 {event['tool']} — result", expanded=False):
                    st.json(event["data"])

            elif etype == "thought":
                if event["content"].strip():
                    st.markdown(event["content"])

            elif etype == "plan":
                plan_text = event["content"]
                st.markdown("### 📋 Your Action Plan")
                st.markdown(f"<div class='plan-box'>{plan_text}</div>",
                            unsafe_allow_html=True)
                # Surface knowledge-base citations clearly, if any were retrieved.
                kb = agent.state.get("kb") or {}
                cites = kb.get("citations") if isinstance(kb, dict) else None
                if cites:
                    with st.expander("📚 Sources", expanded=True):
                        for c in cites:
                            st.markdown(f"- {c}")

            elif etype == "final":
                final_text = event["content"]
                if final_text.strip():
                    st.markdown(final_text)

        # Store a compact version for the history replay.
        st.session_state.messages.append(
            {"role": "assistant", "content": plan_text or final_text or "Done."}
        )
