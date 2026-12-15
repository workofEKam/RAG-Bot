import asyncio
import json
import os
import queue
import threading
import time
import streamlit as st
from dotenv import load_dotenv
from google import genai

load_dotenv()

if not os.getenv("GEMINI_API_KEY") and "GEMINI_API_KEY" in st.secrets:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

from rag_gemini import KNOWLEDGE_FILE, build_index, load_chunks, retrieve

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY not found in .env file.")
    st.stop()

client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
MODEL = "gemini-4-live"
CONFIG = {
    "response_modalities": ["AUDIO"],
    "output_audio_transcription": {},
}

USER_AVATAR = "https://images.unsplash.com/photo-1535713875002-d1d0cf377fde?auto=format&fit=crop&w=128&q=80"
BOT_AVATAR = "https://images.unsplash.com/photo-1677442136019-21780ecad995?auto=format&fit=crop&w=128&q=80"

SAMPLE_QUESTIONS = [
    "What did Ekam build at Accenture?",
    "Tell me about the OneVote project",
    "What is Ekam's technical stack?",
]


@st.cache_resource
def get_rag_index():
    chunks = load_chunks(KNOWLEDGE_FILE)
    return build_index(chunks)


def stream_live(prompt: str):
    """Bridge async Gemini Live API chunks to a sync generator for st.write_stream."""
    q: queue.Queue[str | None] = queue.Queue()

    async def _run():
        try:
            async with client.aio.live.connect(model=MODEL, config=CONFIG) as session:
                await session.send_client_content(
                    turns={"role": "user", "parts": [{"text": prompt}]},
                    turn_complete=True,
                )
                async for msg in session.receive():
                    sc = msg.server_content
                    if sc:
                        if sc.output_transcription and sc.output_transcription.text:
                            q.put(sc.output_transcription.text)
                        if sc.turn_complete:
                            break
        finally:
            q.put(None)

    thread = threading.Thread(target=lambda: asyncio.run(_run()), daemon=True)
    thread.start()

    while True:
        chunk = q.get()
        if chunk is None:
            break
        for word in chunk.split(" "):
            if word:
                yield word + " "
                time.sleep(0.02)


def render_copy_button(text: str):
    """Render a minimal shadcn-style Copy action button."""
    payload = json.dumps(text).replace("</", "<\\/")
    st.iframe(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
          <style>
            html, body {{
              margin: 0;
              padding: 0;
              background: transparent;
              font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
            }}
            .copy-btn {{
              display: inline-flex;
              align-items: center;
              gap: 6px;
              min-height: 28px;
              min-width: 28px;
              padding: 4px 8px;
              border-radius: 8px;
              border: 1px solid transparent;
              background: transparent;
              color: #71717a;
              font-size: 12px;
              font-weight: 500;
              cursor: pointer;
              transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease;
            }}
            .copy-btn:hover {{
              background: rgba(161, 161, 170, 0.16);
              color: #a1a1aa;
              border-color: rgba(161, 161, 170, 0.25);
            }}
            .copy-btn:focus-visible {{
              outline: 2px solid #71717a;
              outline-offset: 2px;
            }}
            .copy-btn.copied {{
              color: #10b981;
            }}
          </style>
        </head>
        <body>
          <button
            id="btn"
            type="button"
            class="copy-btn"
            aria-label="Copy"
            title="Copy response"
            onclick="copyText()"
          >
            <svg id="icon-copy" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <rect width="14" height="14" x="8" y="8" rx="2" ry="2"></rect>
              <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"></path>
            </svg>
            <svg id="icon-check" style="display:none" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M20 6 9 17l-5-5"></path>
            </svg>
            <span id="label">Copy</span>
          </button>
          <script>
            const TEXT = {payload};
            async function copyText() {{
              const btn = document.getElementById("btn");
              const iconCopy = document.getElementById("icon-copy");
              const iconCheck = document.getElementById("icon-check");
              const label = document.getElementById("label");
              try {{
                await navigator.clipboard.writeText(TEXT);
              }} catch (e) {{
                const ta = document.createElement("textarea");
                ta.value = TEXT;
                document.body.appendChild(ta);
                ta.select();
                document.execCommand("copy");
                document.body.removeChild(ta);
              }}
              btn.classList.add("copied");
              iconCopy.style.display = "none";
              iconCheck.style.display = "block";
              label.textContent = "Copied";
              setTimeout(() => {{
                btn.classList.remove("copied");
                iconCopy.style.display = "block";
                iconCheck.style.display = "none";
                label.textContent = "Copy";
              }}, 1500);
            }}
          </script>
        </body>
        </html>
        """,
        height=34,
    )


def inject_styles():
    st.markdown(
        """
        <style>
          .block-container {
            max-width: 780px;
            padding-top: 2rem;
            padding-bottom: 5rem;
          }
          .rag-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.9rem 1.15rem;
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 14px;
            margin-bottom: 1.25rem;
          }
          .rag-title {
            font-size: 1.05rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            margin: 0;
          }
          .rag-badge {
            font-size: 0.78rem;
            opacity: 0.75;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            border: 1px solid rgba(128, 128, 128, 0.25);
          }
          .rag-empty {
            text-align: center;
            padding: 2.25rem 1rem 1.25rem;
          }
          .rag-empty h2 {
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
          }
          .rag-empty p {
            font-size: 0.9rem;
            opacity: 0.75;
            margin-bottom: 1rem;
          }
          div[data-testid="stChatMessage"] {
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 16px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
          }
          div[data-testid="stChatMessage"] img {
            border-radius: 999px;
            object-fit: cover;
          }
          div.stButton > button {
            border-radius: 999px;
            font-size: 0.82rem;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def handle_question(question: str, index):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)

    top_chunks = retrieve(question, index, top_k=2)
    context = "\n\n".join(top_chunks)
    prompt = (
        "You are askEkam, a friendly AI assistant that tells visitors about Ekamjot Singh. "
        "Answer the question using only the context below. "
        "If the answer is not in the context, politely say you don't have that detail yet.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        answer = st.write_stream(stream_live(prompt))
        render_copy_button(answer)
        with st.expander(f"Sources ({len(top_chunks)})"):
            st.markdown("\n\n---\n\n".join(top_chunks))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "context": top_chunks}
    )


st.set_page_config(
    page_title="askEkam — Chat with Ekam's AI",
    page_icon="✨",
    layout="centered",
)
inject_styles()

with st.spinner("Loading askEkam..."):
    index = get_rag_index()

st.markdown(
    """
    <div class="rag-header">
      <div class="rag-title">✨ askEkam</div>
      <div class="rag-badge">Ekamjot Singh · AI Portfolio Assistant</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if not st.session_state.messages and not st.session_state.pending_question:
    st.markdown(
        """
        <div class="rag-empty">
          <h2>Hi, I'm askEkam 👋</h2>
          <p>Ask me anything about Ekamjot Singh — his Accenture internship, projects, technical stack, or achievements.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(len(SAMPLE_QUESTIONS))
    for col, sample in zip(cols, SAMPLE_QUESTIONS):
        with col:
            if st.button(sample, use_container_width=True):
                st.session_state.pending_question = sample
                st.rerun()

for msg in st.session_state.messages:
    avatar = USER_AVATAR if msg["role"] == "user" else BOT_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_copy_button(msg["content"])
        if msg.get("context"):
            with st.expander(f"Sources ({len(msg['context'])})"):
                st.markdown("\n\n---\n\n".join(msg["context"]))

typed_question = st.chat_input("Ask anything about Ekam...")
active_question = typed_question or st.session_state.pending_question
if active_question:
    st.session_state.pending_question = None
    handle_question(active_question, index)
