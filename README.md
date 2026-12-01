# NovaCell Telecom Customer Care Chatbot (RAG)

Built against [PRD.md](PRD.md). Answers Tier-1 telecom questions using **only** the FAQ,
resolved tickets and PDF guide in `data/`. It runs the Qwen3.6-27B model on Groq,
local MiniLM embeddings, ChromaDB, LangChain (LCEL), and Streamlit.

## Setup (project-local venv only)

```powershell
uv venv .venv --python 3.13          # or: python -m venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
copy .env.example .env               # then put your GROQ_API_KEY in .env
.venv\Scripts\python.exe ingest_all.py
```

## Run

```powershell
.venv\Scripts\python.exe -m streamlit run app.py   # browser UI
.venv\Scripts\python.exe main.py                   # CLI REPL (type 'quit' to exit)
```

## Layout

| File | Purpose |
|---|---|
| `config.py` | Model names, top-k, chunking, paths |
| `store.py` | Local embeddings + persistent Chroma helpers |
| `ingest_faq.py` / `ingest_tickets.py` / `ingest_guides.py` | Idempotent loaders (drop and rebuild collection) |
| `ingest_all.py` | Runs all three |
| `retriever.py` | Parallel top-3 retrieval per collection, source-labelled context |
| `chain.py` | Grounded prompt → ChatGroq (temp 0, reasoning_effort="none") → StrOutputParser |
| `app.py` | Streamlit chat: streaming, sample questions, clear, Sources expander, 👍/👎 |
| `main.py` | CLI REPL |
| `logs/interactions.jsonl` | Answers + feedback (`type: answer` / `type: feedback`, joined on `id`) |

## Keeping knowledge current (support ops)

- Edit `data/faq.csv`, then run `python ingest_faq.py`.
- Add rows to `data/tickets.db` (`status='resolved'`), then run `python ingest_tickets.py`.
- Replace `data/telecom_guide.pdf`, then run `python ingest_guides.py`.

Restart the Streamlit app afterwards so it reloads the collections.

## Adding a new knowledge source

Write `ingest_<name>.py` that calls `store.rebuild_collection("<name>", docs, ids)`,
then add `"LABEL": "<name>"` to `COLLECTIONS` in `retriever.py`.
