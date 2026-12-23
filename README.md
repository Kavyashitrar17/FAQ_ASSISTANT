# Airtel FAQ Assistant

A retrieval-augmented chatbot that answers customer-support questions about Airtel services from a 340-question FAQ knowledge base, in English and Hinglish. It combines FAISS semantic search, BM25 keyword search, Reciprocal Rank Fusion and a cross-encoder reranker, and it ships with an evaluation harness that measures the retrieval quality instead of asserting it.

> The FAQ content is a project knowledge base, not official Airtel documentation. This project is not affiliated with Bharti Airtel.

## What it does

- **Hybrid retrieval:** FAISS (sentence-transformers) and BM25, fused with Reciprocal Rank Fusion, then reranked by a cross-encoder.
- **Conversation handling:** intent classification (greeting, closing, continuation, clarification, new query), query rewriting for follow-ups, structured slot memory (service, issue, device, completed steps).
- **Scope control:** questions that are not about Airtel services are refused with a fixed reply instead of being answered from unrelated FAQs (rules first: distinctive Airtel/telecom words let a question through, competitor and clearly different-topic words refuse it; generic words such as "bill", "data" or "account" are not enough, so those questions get one short LLM yes/no check).
- **Grounding note:** a lexical check appends a caution when an answer contains numbers that are not in the retrieved FAQ text, or shares too little vocabulary with it. It is not a semantic hallucination detector.
- **Language:** English and Hinglish detection, answers in the user's language.
- **Swappable LLM:** local Ollama (default) or any OpenAI-compatible hosted API, chosen by environment variable.
- **Observability:** one JSON line per request (stage latencies, retrieved FAQs, refusal reason) and a thumbs up/down in the UI, both written to `logs/`.

## Architecture

```text
Question ─► language + intent ─► scope check ──(out of scope)──► fixed refusal
                                     │
                                     ▼
                        query rewrite (follow-ups only)
                                     │
                         ┌───────────┴───────────┐
                         ▼                       ▼
                   FAISS semantic            BM25 keyword
                         └───────────┬───────────┘
                                     ▼
                          Reciprocal Rank Fusion
                                     ▼
                           cross-encoder rerank
                                     ▼
                       prompt (context + slots + history)
                                     ▼
                          LLM (Ollama or hosted API)
                                     ▼
                         grounding note ─► streamed answer
```

## Quick start

### 1. Local, with Ollama

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

ollama pull llama3.2:3b
python -m ingestion.ingest       # builds vector_store/ (run from the project root)
uvicorn backend.api:app --port 8000
streamlit run frontend/app.py    # second terminal
```

Open http://localhost:8501. API docs are at http://localhost:8000/docs.

### 2. With a hosted LLM (much faster than CPU Ollama)

Copy `.env.example` to `.env` and set:

```text
LLM_PROVIDER=openai_compatible
LLM_API_BASE_URL=https://api.groq.com/openai/v1     # any OpenAI-compatible provider
LLM_API_KEY=...
LLM_API_MODEL=<model name at that provider>
```

### 3. Docker

Status: the compose files are validated with `docker compose config` and checked by `testing/test_deployment_config.py`, but **the image has not yet been built and started end to end** by the author. Treat it as untested until you have run the checklist in `APPLY.md` once.

**a) Hosted LLM (default).** No Ollama container.

```bash
cp .env.example .env          # then fill in LLM_API_BASE_URL, LLM_API_KEY, LLM_API_MODEL
docker compose up --build
```

If `LLM_PROVIDER=openai_compatible` and one of the three `LLM_API_*` values is empty, the `api` container stops at startup and names the missing variable (`docker compose logs api`).

**b) Ollama in Docker (slow on CPU).**

```bash
docker compose -f docker-compose.yml -f docker-compose.ollama.yml up --build
```

The first start downloads the model (about 2 GB) through the one-shot `ollama-pull` service; the API starts after it finishes. This file forces `LLM_PROVIDER=ollama` and `OLLAMA_BASE_URL=http://ollama:11434` inside the containers, whatever `.env` says.

**c) Ollama already running on your PC.** Put this in `.env`, then run the command from (a):

```text
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

The image bakes in the search indexes and models, so it starts without a separate ingestion step. API on port 8000 (`/health` reports the active provider), UI on 8501.

## Configuration

Every setting in `backend/config.py` can be set by an environment variable of the same name (or in `.env`).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` (Docker default: `openai_compatible`) | `ollama` or `openai_compatible` |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2:3b` | local model server |
| `LLM_API_BASE_URL` / `LLM_API_KEY` / `LLM_API_MODEL` | empty | hosted provider |
| `SCOPE_CHECK_MODE` | `rules+llm` | `off`, `rules` (no extra LLM call) or `rules+llm` |
| `EMBEDDING_MODEL` / `RERANKER_MODEL` | MiniLM-L6 / ms-marco MiniLM | retrieval models |
| `FAISS_PATH` / `BM25_PATH` | `vector_store/...` | index locations |
| `GROUNDING_CHECK_ENABLED` | `true` | append a note to unsupported answers |
| `DEBUG_ENDPOINTS` | `false` | expose `/cache` and `/routes` |
| `BACKEND_URL` | `http://127.0.0.1:8000` | where the Streamlit UI finds the API |

## Evaluation

Quality is measured, not claimed. All numbers come from files in `eval/results/`.

| File | Purpose |
|---|---|
| `eval/golden.csv` | 60 customer-style queries (English, Hinglish, typos, ambiguous, out-of-scope). **Development set**: use it while building. |
| `eval/heldout.csv` | 90 further queries written by a model that never saw the FAQ data, then labelled. **Frozen test set**: do not tune on it. |
| `eval/evaluate_retrieval.py` | FAISS vs BM25 vs hybrid RRF vs hybrid + reranker, no service hint. Recall@1, Recall@3, MRR@5, 95% intervals, per-category breakdown. |
| `eval/refusal_check.py` | Against the running API: correct refusals of out-of-scope questions and false refusals of valid ones. |
| `eval/latency_benchmark.py` | P50 / P95 time to first token and total time. |

```bash
python -m eval.validate_golden eval/heldout.csv          # check a labelled file
python -m eval.evaluate_retrieval                        # development set
python -m eval.evaluate_retrieval --golden eval/heldout.csv --out eval/results/heldout.json
python -m eval.evaluate_retrieval --min-recall3 0.80     # exit code 4 if the floor is missed
python -m eval.refusal_check                             # backend must be running
python -m eval.latency_benchmark --n 30 --label "llama3.2:3b on <your CPU>"
```

### Results

Development set (`eval/golden.csv`, 39 scored queries, no service filter, run on 2026-12-21):

| Configuration | Recall@1 | Recall@3 | MRR@5 |
|---|---|---|---|
| FAISS only | 64.1% | 79.5% | 0.721 |
| BM25 only | 53.8% | 71.8% | 0.634 |
| Hybrid RRF | 66.7% | 76.9% | 0.710 |
| Hybrid RRF + rerank | 64.1% | 87.2% | 0.748 |

With 39 queries the 95% interval for Recall@3 is about ±10 points, so the differences between rows are within noise. Hinglish is the weakest category (75% Recall@3 with the reranker). Held-out, refusal and latency results are added to `eval/results/` as they are measured; see `eval/AUDIT.md` for method, caveats and the history of the first (invalid) benchmark.

## Known limitations

- **Hinglish retrieval** is weaker than English: the default embedding model and reranker are English-oriented.
- **Latency** on a CPU with a local 3B model is tens of seconds per answer. A hosted model cuts the generation part; measure with `eval/latency_benchmark.py`.
- **Scope check** is a heuristic. A question with only generic words ("otp nahi aa raha", "bill galat hai") is decided by one small LLM call, so its accuracy depends on the model you run; a question that names Airtel but is not about its services ("who is airtel ceo") passes the rules and relies on the prompt's refusal rule. `eval/refusal_check.py` measures both the refusal and the false-refusal rates.
- **Grounding note** is lexical, so a fluent answer that reuses the right words with the wrong meaning is not caught.
- **Held-out set** queries are model-written, not real customer traffic, and labelled by the same person who built the system. They need independent review before being treated as ground truth.
- Evaluation covers retrieval and refusal behaviour. Answer wording quality is not scored automatically.

## Project structure

```text
backend/
  api.py                  FastAPI app: /chat/stream, /feedback, /health, /metrics
  llm.py                  Ollama / OpenAI-compatible provider switch
  config.py               settings (environment-driven)
  cache_policy.py         when an answer may be cached
  telemetry.py            JSON-lines request and feedback logs
  generation/             prompt, rewriter + intent, scope check, grounding, language detection
  retrieval/              FAISS, BM25, RRF, reranker
  memory/                 slot memory
  multiquery/             splits multi-question messages
  troubleshooting/        guided troubleshooting flows
ingestion/                builds the FAISS and BM25 indexes from data/
frontend/                 Streamlit UI
data/                     7 FAQ JSON files (340 questions)
eval/                     golden/held-out sets, evaluators, audit, results
testing/                  model-free tests (pytest)
```

## Tests and CI

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite needs no models or network: the API tests replace FAISS, BM25, the reranker and the LLM with small fakes, and check scope refusal, cache policy, telemetry and the feedback endpoint. GitHub Actions (`.github/workflows/ci.yml`) runs it on every push, and has a manual job that runs the full retrieval evaluation with a Recall@3 floor.

## Author

Kavyashi Trar, B.Tech Computer Science and Engineering, Manipal University Jaipur.

## License

MIT
