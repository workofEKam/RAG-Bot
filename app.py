import asyncio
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


st.set_page_config(page_title="Gemini 4 Live + RAG", page_icon="✨")
st.title("Gemini 4 Live + RAG")

with st.spinner("Indexing knowledge base..."):
    index = get_rag_index()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("context"):
            with st.expander("Retrieved Context"):
                st.markdown("\n\n---\n\n".join(msg["context"]))

if question := st.chat_input("Ask a question from your knowledge base..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    top_chunks = retrieve(question, index, top_k=2)
    context = "\n\n".join(top_chunks)
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    with st.chat_message("assistant"):
        answer = st.write_stream(stream_live(prompt))
        with st.expander("Retrieved Context"):
            st.markdown("\n\n---\n\n".join(top_chunks))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "context": top_chunks}
    )
