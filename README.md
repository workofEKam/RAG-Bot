# ✨ askEkam

**askEkam** is an interactive AI portfolio assistant built by **Ekamjot Singh** (`eksingh.me`). Visitors can chat with it in real time to learn about Ekam's background, software engineering experience, projects, technical stack, and achievements.

## What It Can Answer
- **Experience:** Advanced Application Engineering Internship at Accenture (Salesforce LWC, Apex, SOQL, enterprise data security)
- **Projects:** OneVote (MERN + TypeScript), License Plate Detection & Recognition (YOLOv8 + OpenCV + EasyOCR), and Faculty Publications Visualization (Python + Pandas + Matplotlib)
- **Skills & Achievements:** C/C++, Python, JavaScript/TypeScript, Next.js, React, Node.js, SQL, 400+ DSA problems, and CYDO Hack CTF

## How It Works
1. Indexes [`knowledge.txt`](knowledge.txt) into semantic chunks using Gemini embeddings (`rag_gemini.py`).
2. Retrieves the most relevant context for each visitor question.
3. Streams grounded, conversational answers in real time through a clean Streamlit chat UI (`app.py`) with a one-click copy action and source snippets.

## Local Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Run the app:

```bash
.venv/bin/streamlit run app.py
```
