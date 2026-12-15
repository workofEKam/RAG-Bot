import asyncio
import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from rag_gemini import KNOWLEDGE_FILE, build_index, load_chunks, retrieve

load_dotenv()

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


async def ask_live(prompt: str) -> str:
    parts = []
    async with client.aio.live.connect(model=MODEL, config=CONFIG) as session:
        await session.send_client_content(
            turns={"role": "user", "parts": [{"text": prompt}]},
            turn_complete=True,
        )
        async for msg in session.receive():
            sc = msg.server_content
            if sc:
                if sc.output_transcription and sc.output_transcription.text:
                    parts.append(sc.output_transcription.text)
                if sc.turn_complete:
                    break
    return "".join(parts)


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
        with st.spinner("Thinking..."):
            answer = asyncio.run(ask_live(prompt))
        st.markdown(answer)
        with st.expander("Retrieved Context"):
            st.markdown("\n\n---\n\n".join(top_chunks))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "context": top_chunks}
    )
