# NovaCell Telecom Customer Care Chatbot (RAG)

Built against [PRD.md](PRD.md) (RAG) and [agent_PRD.md](agent_PRD.md) (agentic refunds). Answers Tier-1 telecom questions using **only** the FAQ,
resolved tickets and PDF guide in `data/`. It runs the Qwen3.6-27B model on Groq,
local MiniLM embeddings, ChromaDB, LangChain (LCEL), and Streamlit.

Each message is first classified as `requirement_inquiry` (answered by the RAG pipeline) or
`refund_request` (handled by a tool-using Refund Agent with deterministic guardrails).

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
| `main.py` | CLI REPL (`clear` resets, `quit` exits) |
| `llm.py` | Shared Groq model factory (used by RAG, intent and refund agent) |
| `conversation.py` | Session history; last 4 exchanges are passed to the LLM |
| `assistant.py` | Orchestrator: intent detection, then RAG or Refund Agent |
| `intent.py` | Structured LLM classifier (keyword fallback if the LLM call fails) |
| `refund_agent.py` | Refund workflow state machine + LLM tool calling |
| `refund_tools.py` | `get_user_account`, `validate_refund`, `process_refund`, `submit_to_support` |
| `refund_data.py` | Hard-coded demo account (`user_123`: ₹999 and ₹499 recharges) |
| `agent_trace.py` | Step log, mirrored to `logs/agent.log` |
| `tests/test_refund.py` | Offline guardrail tests (no API key needed) |
| `demo_scenarios.py` | Runs the agent PRD's 7 demo scenarios against the live model |
| `logs/interactions.jsonl` | Answers + feedback (`type: answer` / `type: feedback`, joined on `id`) |

## Refund agent

The user is hard-coded as `user_123` (treated as the signed-in user). The LLM can only call
`get_user_account` and `validate_refund`; the code decides everything else:

| Request | Outcome |
|---|---|
| Eligible, ₹499 or less | Shows **Confirm Refund / Cancel**; a simulated refund runs only after an explicit "yes" |
| Eligible, above ₹499 | Submitted to the Support Team; never processed by the app |
| Too old (>7 days), already refunded, not completed, more than the recharge, or ≤ 0 | Rejected with the reason |
| No amount given | Offers the single eligible recharge, or asks which one |

Refunds are simulated: no real payment or billing system is called. The sidebar's
**Demo account** panel shows the recharges and can age them to 15 days (scenario 3) or reset them.

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t .   # offline guardrail tests
.venv\Scripts\python.exe demo_scenarios.py                    # live run of all 7 scenarios
```

## Keeping knowledge current (support ops)

- Edit `data/faq.csv`, then run `python ingest_faq.py`.
- Add rows to `data/tickets.db` (`status='resolved'`), then run `python ingest_tickets.py`.
- Replace `data/telecom_guide.pdf`, then run `python ingest_guides.py`.

Restart the Streamlit app afterwards so it reloads the collections.

## Adding a new knowledge source

Write `ingest_<name>.py` that calls `store.rebuild_collection("<name>", docs, ids)`,
then add `"LABEL": "<name>"` to `COLLECTIONS` in `retriever.py`.
