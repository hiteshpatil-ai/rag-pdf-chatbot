# RAG PDF Chatbot: hybrid retrieval with page and line citations

Ask a question in plain English and get an answer drawn only from your PDFs, with the exact source:

```
Q: What obligations do providers of high-risk AI systems have?
A: Providers of high-risk AI systems must:
- Ensure their high-risk AI systems comply with the requirements in Section 2 [1].
- Indicate their name, registered trade name or trademark, and contact address [1].
- Maintain a quality management system that complies with Article 17 [1].
- Keep the documentation referred to in Article 18 [1].

Sources:
[1] OJ_L_202401689_EN_TXT.pdf · p.62 · line 1
```

If the answer isn't in the documents, the bot says **"Not in my PDFs."** instead of guessing:

```
Q: Who won the 2011 cricket world cup?
A: Not in my PDFs.
```

<!-- Add your demo GIF here: ![demo](docs/demo.gif) -->

## Why this is more than a basic RAG demo

| Problem with naive RAG | What this project does |
|---|---|
| Embeddings miss exact terms (codes, names, numbers) | **Hybrid retrieval**: dense vectors + BM25 keyword search |
| Two score scales can't be added together | **Reciprocal Rank Fusion** merges rankings by rank, not by raw score |
| A user's wording doesn't match the document's | **Multi-query expansion**: the LLM writes N rewrites; every rewrite is searched |
| Top-k fills up with overlapping chunks | **MMR** (Maximal Marginal Relevance) trades relevance against redundancy |
| Fused candidates are still noisy | Optional **rerank** by an LLM judge or a local cross-encoder |
| Models invent sources | **Citation validation**: citations to passages the model wasn't given are stripped, and an answer with no valid citation is rejected |
| Fluent but unsupported sentences | **Support check**: every cited sentence is compared with its evidence; unsupported ones are flagged |
| Paying for an LLM call when nothing relevant exists | **Abstain early**: no relevant chunk → no LLM call |
| Re-embedding everything on every run | **Incremental ingestion**: SHA-256 per PDF; only new or changed files are embedded; saved after each PDF |
| Locked to one vendor | **Provider-agnostic**: OpenAI, Claude or Gemini via one env var |

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[PDFs] --> B[pypdf: text per page]
        B --> C[clean + re-join hyphenated words]
        C --> D[sliding window chunks<br/>pdf, page, line_start, line_end]
        D --> E[(vectors.npy)]
        D --> F[(BM25 index)]
    end
    subgraph Query
        Q[question] --> X[multi-query expansion]
        X --> E & F
        E & F --> R[Reciprocal Rank Fusion]
        R --> RR[rerank: LLM / cross-encoder]
        RR --> M[MMR diversity]
        M --> G[LLM with numbered passages]
        G --> V[citation validation<br/>+ support check]
        V --> OUT[answer + PDF · page · line]
    end
```

### Retrieval in detail

1. **Chunking**: a window of `CHUNK_LINES` lines with `CHUNK_OVERLAP` lines of overlap, so a fact crossing a boundary still lands whole in one chunk. Each chunk keeps its 1-based page and line numbers, which is what makes line-level citations possible.
2. **Dense search**: normalised embeddings in a NumPy matrix; a dot product is cosine similarity. `argpartition` gives the top-C in O(n) without a full sort.
3. **BM25 search**: Okapi BM25 over stop-word-filtered tokens. It catches exact matches such as "Article 99" or "72 hours" that embeddings blur.
4. **RRF**: `score(d) = Σ 1 / (k + rank_i(d))` across every list (2 per query × N queries). Documents found by several lists rise to the top.
5. **Rerank** (optional): an LLM scores each candidate 0–10, or a `ms-marco-MiniLM` cross-encoder scores (question, passage) pairs jointly.
6. **MMR**: `λ·relevance − (1−λ)·max_similarity_to_selected` drops near-duplicate windows, so the context holds more distinct facts.

### Generation safeguards

- The system prompt marks passage text as data, not instructions (a first defence against prompt injection hidden in PDFs).
- Answers must cite `[n]` markers. Markers that point outside the supplied passages are removed, and an answer left with no citations becomes "Not in my PDFs."
- `support_ratio` checks what share of each sentence's content words appear in the cited passages, and flags sentences below the threshold in the API and UI.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui,dev,gemini,local]"   # or ,anthropic for Claude
cp .env.example .env                      # set LLM_PROVIDER and the matching API key

cp ~/documents/*.pdf data/pdfs/
ragbot ingest data/pdfs                   # incremental: re-run any time
ragbot ask "What AI practices are prohibited?" --debug
ragbot chat
```

**API:** `uvicorn ragbot.api:app --reload`, then open http://localhost:8000/docs

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"How soon must a personal data breach be reported?"}'
```

**UI:** `streamlit run app/streamlit_app.py` (upload PDFs, chat, expand each source, toggle retrieval details)

**Docker:** `docker build -t ragbot . && docker run -p 8000:8000 --env-file .env -v $PWD/index:/app/index ragbot`

### Switching provider

| Provider | `.env` |
|---|---|
| OpenAI | `LLM_PROVIDER=openai`, `EMBED_PROVIDER=openai` |
| Claude | `LLM_PROVIDER=anthropic`, `EMBED_PROVIDER=local` (Anthropic has no embeddings API) |
| Gemini | `LLM_PROVIDER=gemini`, `EMBED_PROVIDER=gemini` or `local` |
| No API key for embeddings | `EMBED_PROVIDER=local` (sentence-transformers on CPU) |

Changing the embedding model invalidates the stored vectors; the index notices and rebuilds.

**Rate limits.** Gemini's free tier allows 100 embedded texts per minute. The Gemini embedder budgets texts with a sliding-window limiter (`EMBED_RPM`, default 90), honours the server's `retry in Ns` hint on HTTP 429, and the index is saved after every PDF, so an interrupted ingest resumes where it stopped instead of starting over. For large documents, `EMBED_PROVIDER=local` avoids the quota entirely; the results below use it.

## Measuring retrieval

`data/retrieval_eval.csv` holds 36 hand-labelled questions over four documents: the EU AI Act (Regulation 2024/1689), the Law Society of Ireland AI Use Policy template, and two of my MSc research write-ups on fairness and explainability in chest X-ray CNNs. Every gold page was checked by opening the PDF, not by asking the bot, and questions are deliberately phrased differently from the source text (for example "Is a government allowed to give citizens a social score?" for Article 5). `page` accepts several pages (`51|52`) where the answer crosses a page break.

The PDFs are not committed. The AI Act is available from EUR-Lex (OJ L, 2024/1689) and the policy template from the Law Society of Ireland website.

Compare strategies:

```bash
python scripts/benchmark_retrieval.py data/retrieval_eval.csv --k 6
```

It prints Recall@k and MRR for dense, BM25, hybrid RRF and hybrid + MMR. It makes no LLM calls, only embeddings.

### Results

36 labelled questions, k = 6, embeddings `all-MiniLM-L6-v2` (local, CPU), 1,067 chunks from 4 PDFs.

| Strategy | Recall@6 | MRR |
|---|---|---|
| dense | 66.7% | 0.484 |
| BM25 | 63.9% | 0.443 |
| **hybrid RRF** | **72.2%** | **0.484** |
| hybrid RRF + MMR | 69.4% | 0.446 |

**Findings**
- Hybrid retrieval beats either method alone by 5.5–8.3 points of recall. Dense search misses exact terms such as article numbers and "72 hours"; BM25 misses paraphrases such as "social score" for Article 5.
- MMR costs about 3 points of page-level recall on this set: removing overlapping windows sometimes removes the only chunk from the gold page. It stays in the pipeline because it gives the LLM more distinct facts per answer, but the trade-off is measured, not assumed.
- Raising top-k from 4 to 6 let the answer to "What AI practices are prohibited?" cover more of Article 5's list, which spans a page break.

Documents: EU AI Act, Regulation 2024/1689 (144 pages), Law Society of Ireland AI Use Policy template (25 pages), and two of my MSc write-ups on fairness and explainability in chest X-ray CNNs (25 and 10 pages).

## Measured end to end

Retrieval recall is only part of the picture, so the whole bot was tested in two follow-on projects:

- **Answer quality: [rag-evals](https://github.com/hiteshpatil-ai/rag-evals).** 50 questions (30 easy, 10 tricky, 10 not in the PDFs), each answer checked for key facts, the right cited page, and an LLM judge's verdict. Changing one setting per run, the score went from **30/50** (top-3 passages) to **38/50** (top-6) to **46/50** (top-6 reranked by a local cross-encoder). The bot answered "Not in my PDFs." to all 10 out-of-scope questions in every run. Adding LLM query rewrites on top scored 44/50 for an extra LLM call per question, so it was not kept.
- **Security: [rag-guardrails](https://github.com/hiteshpatil-ai/rag-guardrails).** 95 prompt-injection, exfiltration and personal-data attacks. On gemini-3.5-flash-lite, 5.3% of attacks succeeded against this bot and 1.1% behind the full guardrail stack. The main risk turned out to be personal data inside retrieved documents, not instruction attacks.

Best measured configuration: `TOP_K=6`, `RERANKER=cross-encoder`, `MULTI_QUERY=0`.

## Tests

```bash
pytest -q
```

The tests run offline: they generate PDFs with reportlab, use a feature-hashing embedder and a scripted fake LLM. They cover chunk boundaries, line-number preservation, RRF, MMR, the rate limiter, incremental re-indexing, citation validation, rejection of fake citations, early abstention and the API contract. CI runs ruff and pytest on Python 3.11 and 3.12.

## Project layout

```
src/ragbot/
  config.py      settings from env
  llm.py         OpenAI / Anthropic / Gemini / fake, with retry and token accounting
  embeddings.py  OpenAI / Gemini / local / hash embedders, rate limiter
  ingest.py      PDF → line-addressed sliding-window chunks
  index.py       dense matrix + BM25, incremental, persisted
  retrieve.py    multi-query, RRF, rerank, MMR
  answer.py      grounded prompt, citation validation, support check
  pipeline.py    wires it together, Langfuse span per question
  api.py         FastAPI
  cli.py         ingest / ask / chat
app/streamlit_app.py
scripts/benchmark_retrieval.py
data/retrieval_eval.csv
```

## Design decisions

- **Chunk by lines, not tokens.** Line windows map directly onto "page X, line Y", which is what a reader checks. Token chunkers lose that mapping.
- **NumPy rather than a vector DB.** For tens of thousands of chunks, exact search in memory takes milliseconds and has zero ops cost. The `HybridIndex` interface is small enough to swap in pgvector or FAISS later.
- **RRF over weighted score sums.** BM25 scores are unbounded and corpus-dependent; cosine lies in [-1, 1]. Rank fusion needs no calibration.
- **Fail-open optimisations, fail-closed answers.** If query expansion or rerank errors, retrieval still runs. If citations don't check out, the user gets "Not in my PDFs" rather than an unsupported answer.

## Next steps

- Highlight cited lines inside a PDF viewer
- Table and figure extraction (pdfplumber / layout models)
- Semantic cache in front of `ask()`: done in [semantic-cache](https://github.com/hiteshpatil-ai/semantic-cache) (21.8% of questions from cache, zero wrong answers served)
- Full eval suite with an LLM judge: done in [rag-evals](https://github.com/hiteshpatil-ai/rag-evals)
