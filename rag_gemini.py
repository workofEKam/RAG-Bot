import math
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

client = genai.Client(api_key=api_key)
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"
KNOWLEDGE_FILE = Path(__file__).parent / "knowledge.txt"


def load_chunks(path: Path) -> list[str]:
    """Split the knowledge file into non-empty paragraph chunks."""
    text = path.read_text(encoding="utf-8")
    return [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]


def embed_text(text: str) -> list[float]:
    """Generate an embedding vector using Gemini's embedding model."""
    result = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return result.embeddings[0].values


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_index(chunks: list[str]) -> list[tuple[str, list[float]]]:
    """Embed all chunks and return (chunk, vector) pairs."""
    return [(chunk, embed_text(chunk)) for chunk in chunks]


def retrieve(query: str, index: list[tuple[str, list[float]]], top_k: int = 2) -> list[str]:
    """Return the top_k most relevant chunks for the query."""
    query_vec = embed_text(query)
    scored = [(cosine_similarity(query_vec, vec), chunk) for chunk, vec in index]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]


def answer_question(query: str, context_chunks: list[str]) -> str:
    """Generate an answer grounded in the retrieved context."""
    context = "\n\n".join(context_chunks)
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )
    response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return response.text


def main():
    chunks = load_chunks(KNOWLEDGE_FILE)
    print(f"Indexing {len(chunks)} chunks from {KNOWLEDGE_FILE.name}...")
    index = build_index(chunks)
    print("RAG pipeline ready! (type 'exit' or 'quit' to stop)\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        top_chunks = retrieve(query, index, top_k=2)
        answer = answer_question(query, top_chunks)
        print(f"\nGemini: {answer}\n")


if __name__ == "__main__":
    main()
