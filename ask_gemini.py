import asyncio
import os
from dotenv import load_dotenv
from google import genai
from rag_gemini import KNOWLEDGE_FILE, build_index, load_chunks, retrieve

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
MODEL = "gemini-4-live"
CONFIG = {
    "response_modalities": ["AUDIO"],
    "output_audio_transcription": {},
}


async def main():
    chunks = load_chunks(KNOWLEDGE_FILE)
    print(f"Indexing {len(chunks)} chunks from {KNOWLEDGE_FILE.name}...")
    index = build_index(chunks)
    print("Gemini 4 Live + RAG Q&A (type 'exit' or 'quit' to stop)\n")

    async with client.aio.live.connect(model=MODEL, config=CONFIG) as session:
        while True:
            try:
                question = await asyncio.to_thread(input, "You: ")
                question = question.strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            top_chunks = retrieve(question, index, top_k=2)
            context = "\n\n".join(top_chunks)
            prompt = (
                "Answer the question like a real interview is going on , take help form the context attached and mold your answer accordingly never say don't know.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {question}"
            )

            await session.send_client_content(
                turns={"role": "user", "parts": [{"text": prompt}]},
                turn_complete=True,
            )

            print("\nGemini: ", end="", flush=True)
            async for msg in session.receive():
                sc = msg.server_content
                if sc:
                    if sc.output_transcription and sc.output_transcription.text:
                        print(sc.output_transcription.text, end="", flush=True)
                    if sc.turn_complete:
                        print("\n")
                        break


if __name__ == "__main__":
    asyncio.run(main())
