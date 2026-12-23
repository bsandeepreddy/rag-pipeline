# RAG Pipeline with Hybrid Search

Answers questions over a company's own documents, with answers that cite
exactly which internal doc they came from instead of making things up.

## The problem this solves

Ask ChatGPT a question about your company's deployment policy and it will
either tell you it doesn't know, or — worse — guess something plausible-
sounding and present it as fact. It has never seen your internal docs, so
it can't answer correctly, and it usually won't tell you that clearly
enough.

RAG ("Retrieval-Augmented Generation") is the standard fix: before the
model answers, you search your own documents for the relevant passages and
hand those to the model as context, with instructions to answer *only* from
what it was given and to say so if the answer isn't in there. The model
then isn't reciting from memory — it's reading the passages you handed it
and summarizing them, the same way you'd ask a coworker "can you answer
this using only the attached doc?"

This project is a working version of that: you upload documents once, then
ask questions over them and get back an answer with citations — "[1]", "[2]"
etc. — pointing at the exact chunk of the exact document each claim came
from, so you can verify it.

"Hybrid search" means it doesn't search just one way. It combines two
different search techniques before answering:
- **Semantic ("dense") search** — matches on *meaning*, so "time off policy"
  finds a doc titled "PTO guidelines" even though no words overlap.
- **Keyword ("BM25") search** — matches on *exact terms*, which catches
  things semantic search can miss, like an exact error code, a ticket
  number, or a specific product name.

Combining both (and then re-ranking the combined results) consistently
finds more of what you're actually looking for than either one alone.

## Architecture

```
 Ingestion                         Retrieval (per query)                Generation
 ─────────                         ──────────────────────               ──────────
 files (.pdf/.docx/.md/...)        question
      │                                │
      ▼                                ├──────────────┬───────────────┐
 unstructured.partition()              ▼              ▼               │
      │                            dense search    BM25 search        │
      ▼                            (Qdrant /       (rank_bm25,        │
 title-aware, token-bounded        pgvector)        in-process)       │
 chunker (tiktoken-bounded,             │              │               │
 ~400 tok, 60 tok overlap)              └──────┬───────┘               │
      │                                        ▼                      │
      ├──► embed (OpenAI /           Reciprocal Rank Fusion            │
      │     local sentence-                    │                      │
      │     transformers)                      ▼                      │
      │                               cross-encoder rerank             │
      ├──► vector store                        │                      │
      │     (Qdrant or pgvector)                ▼                      │
      │                               top-k chunks ──────► numbered context [1][2]..
      └──► BM25 index (rank_bm25)                                      │
                                                                        ▼
                                                           GPT-4o / Claude, grounded
                                                           prompt requiring [n] citations
                                                                        │
                                                                        ▼
                                                           answer + filtered citation list
```

## Why these choices

- **Both pgvector and Qdrant** are implemented behind one `VectorStore`
  interface (`app/retrieval/vector_store/`) — pick with
  `RAG_VECTOR_STORE_BACKEND=qdrant|pgvector`. Qdrant is the docker-compose
  default (zero-config HNSW index, fast to stand up); pgvector is there for
  teams that would rather not run another stateful service alongside a
  Postgres they already operate.
- **BM25 is plain Python (`rank_bm25`)**, not a vector-store-specific sparse
  feature. That keeps hybrid search identical regardless of which vector
  store backend is selected, and keeps the fusion logic (`hybrid_retriever.py`)
  testable with zero external services.
- **Fusion is Reciprocal Rank Fusion, not a weighted score sum.** Dense
  cosine similarity and BM25 scores live on incomparable scales; RRF only
  looks at rank position in each list, so it needs no per-corpus score
  normalization or hand-tuned weight to combine them fairly. See the
  docstring in `app/retrieval/hybrid_retriever.py`.
- **Reranking is a local cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`
  via sentence-transformers), not a paid reranking API, so the whole stack
  runs with just an LLM API key (or none, with `RAG_LLM_BACKEND` pointed at
  a local model you add) plus one-time model downloads.
- **GPT-4o and Claude are both wired as generation backends**
  (`RAG_LLM_BACKEND=openai|anthropic`) behind one `LLMProvider` interface.
- **Citations are extracted from the answer text, not assumed.** The prompt
  requires `[n]` markers after every claim; `extract_used_citations()`
  parses which markers the model actually used and returns only those
  chunks as cited sources (falling back to returning all candidate chunks
  if the model didn't use the format at all, instead of silently returning
  nothing) — see `app/generation/prompt.py`.

## Project layout

```
app/
  config.py                    # pydantic-settings: chunking, retrieval, generation knobs
  models.py                    # Chunk, ScoredChunk, Citation, request/response schemas
  ingestion/
    tokenizer.py                # tiktoken wrapper with an offline-safe fallback
    chunker.py                  # title-aware, token-bounded chunking + overlap
    loader.py                   # unstructured.partition() -> normalized elements
    pipeline.py                 # load -> chunk -> embed -> index (vector store + BM25)
  retrieval/
    embeddings.py                # OpenAI / local sentence-transformers embedding providers
    vector_store/
      base.py, qdrant_store.py, pgvector_store.py
    bm25_index.py                 # rank_bm25 index with save/load persistence
    hybrid_retriever.py           # dense + BM25 -> Reciprocal Rank Fusion
    reranker.py                   # cross-encoder reranker (+ no-op fallback)
  generation/
    llm_provider.py                # OpenAI / Anthropic generation adapters
    prompt.py                      # grounded-answer prompt + citation extraction
    answer_service.py              # retrieve -> rerank -> generate -> cite
  main.py                       # FastAPI: POST /ingest, POST /query, GET /healthz
evals/
  eval_dataset.jsonl            # 10 Q&A pairs against sample_docs/ (incl. 1 out-of-scope negative case)
  run_ragas_eval.py             # queries the running API, scores with Ragas
sample_docs/                   # 3 demo policy docs so the pipeline is runnable out of the box
scripts/ingest_cli.py          # CLI: ingest a whole directory via the running API
docker/docker-compose.yml      # Qdrant + Postgres/pgvector + api
tests/                         # 16 tests, all passing -- see "Running tests"
```

## Quickstart

You'll need Docker and Docker Compose installed, and an OpenAI and/or
Anthropic API key. Three sample company-policy documents ship in
`sample_docs/` so there's something to ask questions about immediately,
without needing your own files on hand first.

```bash
cp .env.example .env
# edit .env: real OpenAI and/or Anthropic key

cd docker
docker compose up -d --build
```

That starts the API plus Qdrant (the vector store) and Postgres. Give it a
few seconds to come up, then ingest the sample docs:

```bash
pip install httpx   # the ingest script's only dependency; everything else runs in Docker
python scripts/ingest_cli.py ../sample_docs --remote-dir /srv/sample_docs
```

The `--remote-dir` flag is needed because the API runs inside a container
with its own filesystem, not yours — `docker-compose.yml` mounts
`sample_docs/` into the container at `/srv/sample_docs`, and this flag tells
the ingest script to send that container-side path instead of the path on
your machine. See the comment at the top of `scripts/ingest_cli.py` if
you're ingesting your own documents instead of the samples — either drop
them into the `data/` folder (already mounted to `/srv/data`) or add your
own mount in `docker/docker-compose.yml`.

Ask a question:

```bash
curl -s http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many approvals does a production deployment need?"}' | jq
```

```json
{
  "answer": "A standard production deployment requires two approvals before merge: one from the owning team and one from the Platform team [1].",
  "citations": [
    {"marker": "[1]", "document_id": "deployment-policy", "source": "...sample_docs/deployment-policy.md",
     "title": "Approval Requirements", "chunk_index": 0, "text": "All production deployments require two approvals...", "score": 0.83}
  ],
  "retrieval": {"dense_hits": 12, "bm25_hits": 8, "fused_count": 15, "reranked_count": 5, "latency_ms": 742.1}
}
```

## Running the eval harness

```bash
pip install -r requirements.txt   # if not already done
python scripts/ingest_cli.py ../sample_docs
python evals/run_ragas_eval.py --out results.json
```

This runs all 10 questions in `evals/eval_dataset.jsonl` against the live
API and scores the results with **Ragas**:

- **faithfulness** — does the answer's content actually follow from the
  cited context, or did the model add unsupported claims? This is the
  metric most directly testing "grounded answers."
- **answer_relevancy** — does the answer actually address the question asked?
- **context_precision** — of the chunks retrieved, how many were relevant?
- **context_recall** — did retrieval surface the chunks actually needed to
  answer, measured against `ground_truth`?

Question 10 in the eval set ("refund policy for annual software licenses")
is a deliberate negative case — it's not covered by any sample doc, and a
well-behaved pipeline should score it by *not* fabricating an answer, which
`faithfulness` and `context_recall` will reflect as low/appropriate rather
than confidently wrong.

Ragas' own LLM-as-judge metrics need `OPENAI_API_KEY` in the environment
regardless of which `RAG_LLM_BACKEND` the pipeline itself is configured
with — that's Ragas scoring the output, not the pipeline generating it.

## Known limitations / next steps

- **No streaming.** `/query` returns the full answer in one response.
- **BM25 is in-process and single-node.** Fine to tens of thousands of
  chunks; past that, swap `BM25Index` for a real inverted-index engine
  (OpenSearch/Elasticsearch) behind the same `search()` signature.
- **Token counting falls back to an approximate whitespace count** if
  `tiktoken` can't reach its encoding file (e.g. restricted egress with no
  route to `openaipublic.blob.core.windows.net`) — see
  `app/ingestion/tokenizer.py`. In that mode, `chunk_max_tokens` is a looser
  approximate bound, not an exact one. For an exact bound, make sure that
  host is reachable (or vendor the encoding file) so real tiktoken loads.
- **BM25 on a tiny/degenerate corpus**: classic Okapi IDF can go slightly
  negative when a term appears in most/all of a very small number of
  documents; `BM25Index.search()` filters on "nonzero score" rather than
  "positive score" specifically to avoid dropping genuine matches in that
  case (see the comment in `bm25_index.py`) -- worth knowing if you extend
  the scoring logic.
- **Cost estimation isn't in this project** (that's the companion
  [LLM Gateway](../llm-gateway) project, if you're running both) — this
  service calls OpenAI/Anthropic directly with no budget/rate-limit layer
  in front of it. Point it through that gateway if you want those controls
  here too.
- **No incremental re-embedding on config change.** If you change
  `embedding_backend` or the embedding model, old vectors in the store are a
  different dimensionality/space than new ones — re-ingest everything
  rather than mixing.
- **`unstructured` needs NLTK data for HTML/Markdown parsing** (sentence and
  POS tagging, used to classify title vs. narrative text), which NLTK
  fetches from GitHub on first use if not already present. The `Dockerfile`
  pre-downloads it at build time so the running container needs no runtime
  internet access for this; running the app outside Docker for local dev,
  run once: `python -c "import nltk; nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"`.
  This step (and `tiktoken`'s one-time encoding-file download, above) are
  the only two places ingestion touches the network beyond your configured
  embedding/LLM provider -- this was discovered because the sandbox this was
  built in has a restricted egress allowlist that blocks both, which forced
  it into the open rather than leaving it as a surprise in some other
  restricted-network deployment.

## Running tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -v
```

16 tests cover the chunker (section boundaries, token bounds, oversized-
element hard-splitting), the BM25 index (keyword matching, document
removal, re-ingestion dedup, save/load persistence), hybrid fusion (RRF
scoring formula, cross-list ranking, source-signal labeling), and citation
extraction (marker parsing, fallback behavior, out-of-range markers) — all
pure-Python / no external services required.
