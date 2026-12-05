# Document Intelligence & Search System

An explainable, modular **Document Intelligence & Search System** built with **FastAPI**, **SQLite**, **NLTK**, **`rank-bm25`**, **`sentence-transformers`**, and **Streamlit**. Users can store and manage documents, run **Hybrid Search (BM25 + Semantic Embeddings)**, keyword-only search, or semantic-only search, submit natural-language questions, inspect ranked results with lexical and semantic explanations, and open full documents through a clean web UI.

---

## 1. Technology Stack & Rationale

| Component | Technology | Why Selected & Trade-Offs |
|---|---|---|
| **Language** | Python 3.12 | Fast iteration across web APIs, NLP preprocessing, IR scoring, embeddings, and Streamlit UI in one unified ecosystem. |
| **Backend API** | FastAPI + Pydantic v2 | Strong boundary validation, clean dependency injection, automatic OpenAPI docs (`/docs`), and centralized exception handling. |
| **Database** | SQLite (`sqlite3`) | Zero external server/Docker setup for evaluators, isolated temporary DBs in `pytest`, and transparent SQL/constraint behavior (`ON DELETE CASCADE` for cached embeddings). Easily swappable behind `DocumentRepository`. |
| **Lexical Retrieval** | `rank-bm25` (`BM25Okapi`) | Probabilistic lexical ranking with term-frequency saturation and length normalization across weighted fields (`name`, `description`, `category`, `content`). |
| **Semantic Retrieval** | `sentence-transformers` (`all-MiniLM-L6-v2`) + NumPy | Local offline 384-d embeddings persisted in SQLite (`document_embeddings`) and searched via in-memory L2-normalized NumPy dot product (`< 0.1 ms`), avoiding dual-DB sync drift from external vector stores. |
| **Hybrid Fusion** | Gated Weighted Score Fusion | Combines bounded BM25 and dense cosine scores while gating out noise below both thresholds so out-of-domain queries still return empty results (`0%` false positives). |
| **NLP Preprocessing** | Regex tokenizer + `nltk.SnowballStemmer` + built-in stopwords | Pure-Python stemming without runtime NLTK corpus download failures (`punkt_tab`/`wordnet`), applied identically to documents and BM25 queries. |
| **Duplicate Guard** | SQLite `UNIQUE` + TF-IDF Cosine Similarity | Atomic `(name, category)` uniqueness plus bounded `[0, 1]` symmetric TF-IDF cosine check on `name + description` within the same category to catch near-duplicates. |
| **Frontend** | Streamlit + `httpx` | Pure-Python UI communicating strictly over HTTP with FastAPI—prioritizes functionality, retrieval-mode switching, score breakdowns, and explanations. |
| **Testing & Eval** | `pytest` + `TestClient` + custom IR metrics | Fast isolated unit/integration tests plus side-by-side `keyword` vs. `semantic` vs. `hybrid` evaluation (`Precision@K`, `Recall@K`, `MRR`, `nDCG@K`). |

---

## 2. Project Architecture

The application follows a strict layered architecture with clear boundaries:

```text
+-------------------------------------------------------------------------+
|                       Frontend Layer (Streamlit)                        |
|        frontend/app.py  +  frontend/api_client.py (HTTP via httpx)      |
+-------------------------------------------------------------------------+
                                     | HTTP / JSON
                                     v
+-------------------------------------------------------------------------+
|                    API Layer (FastAPI + Pydantic v2)                    |
|   app/api/routes/{health,search,documents}.py  |  app/schemas/*         |
|   app/main.py (lifespan init + global JSON error handlers)              |
+-------------------------------------------------------------------------+
                  |                                         |
                  v                                         v
+-----------------------------------+     +-------------------------------+
|    Business Logic Layer           |     |   Search & Retrieval Layer    |
|    app/services/document_service  |---->|   app/services/search_service |
|    app/services/duplicate_checker |sync |   preprocessor, bm25_engine,    |
|  - Server UTC timestamps          |     |   embedder, hybrid_engine,      |
|  - Exact + TF-IDF duplicate guard |     |   explainer                     |
+-----------------------------------+     +-------------------------------+
                  |
                  v
+-------------------------------------------------------------------------+
|                 Database Access Layer (DocumentRepository)              |
|        app/repositories/database.py  +  document_repo.py (sqlite3)      |
+-------------------------------------------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                      SQLite Database (data/app.db)                      |
+-------------------------------------------------------------------------+
```

### Folder Structure

```text
DocManager/
├── app/
│   ├── main.py                  # FastAPI app factory, lifespan, global exception handlers
│   ├── config.py                # pydantic-settings configuration (.env support)
│   ├── exceptions.py            # Domain exception hierarchy (400, 404, 409, 503)
│   ├── schemas/                 # Pydantic request/response & error envelope models
│   ├── repositories/            # SQLite connection manager & DocumentRepository
│   ├── services/                # DocumentService, DuplicateChecker, SearchService
│   ├── search/                  # Preprocessor, BM25, Embedder, HybridEngine, Explainer
│   └── api/                     # Dependencies & FastAPI route modules
├── data/
│   ├── sample_documents.json    # 15 movie documents (5 Marvel, 5 Batman, 5 Hollywood Movies)
│   └── seed.py                  # Idempotent CLI & programmatic DB seeder
├── eval/
│   ├── benchmark_queries.json   # Labeled single-target, multi-doc graded & negative queries
│   └── evaluate.py              # Precision@K, Recall@K, MRR, nDCG@K evaluator
├── frontend/
│   ├── api_client.py            # HTTP client wrapping FastAPI endpoints
│   └── app.py                   # Streamlit Search/Viewer & Manage Documents UI
├── tests/
│   ├── conftest.py              # Isolated temp SQLite fixtures
│   ├── unit/                    # Repo, duplicate checker, preprocessor, BM25, client tests
│   ├── integration/             # Health, seed, CRUD & search API integration tests
│   └── test_retrieval_eval.py   # Automated IR quality regression gates
├── .env.example
├── requirements.txt
└── README.MD
```

---

## 3. Database Structure

SQLite table `documents` initialized in `app/repositories/database.py`:

```sql
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_normalized TEXT NOT NULL,
    category TEXT NOT NULL,
    category_normalized TEXT NOT NULL,
    description TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (name_normalized, category_normalized)
);

CREATE INDEX IF NOT EXISTS idx_documents_category_normalized
    ON documents (category_normalized);

CREATE TABLE IF NOT EXISTS document_embeddings (
    document_id INTEGER PRIMARY KEY,
    model_name TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    vector BLOB NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);
```

- **Strict relational columns** on `documents` keep core CRUD clean and aligned with assignment fields, while `document_embeddings` caches 384-d `float32` vectors with automatic `ON DELETE CASCADE` cleanup and lazy backfill on startup.
- **`name_normalized` / `category_normalized`** store trimmed, whitespace-collapsed, lowercased strings for case-insensitive uniqueness and filtering.
- **`created_at` / `updated_at`** are server-generated UTC ISO-8601 timestamps (`...Z`).

---

## 4. API Endpoints

Interactive OpenAPI documentation is available at `/docs` when running the server.

| Method | Endpoint | Purpose | Success Code |
|---|---|---|---|
| `GET` | `/health` | App liveness & SQLite connectivity check (`503` if DB unavailable) | `200 OK` |
| `POST` | `/documents` | Create a document (runs exact + TF-IDF duplicate guard) | `201 Created` |
| `GET` | `/documents` | List all documents (optional `?category=` filter) | `200 OK` |
| `GET` | `/documents/search` | Search documents (`?q=...&mode=hybrid\|keyword\|semantic&limit=10`) | `200 OK` |
| `POST` | `/documents/query` | Natural-language question retrieval (`{"query": "...", "mode": "hybrid", "limit": 10}`) | `200 OK` |
| `GET` | `/documents/{doc_id}` | Retrieve full document by positive integer ID | `200 OK` |
| `PATCH` | `/documents/{doc_id}` | Partially update document (`>= 1` field required) | `200 OK` |
| `DELETE` | `/documents/{doc_id}` | Delete document by ID | `200 OK` |

### Example: Keyword Search (`GET /documents/search?q=wakanda+vibranium`)

```json
{
  "query": "wakanda vibranium",
  "query_type": "keyword",
  "interpreted_terms": ["wakanda", "vibranium"],
  "total_results": 2,
  "message": "Found 2 relevant documents.",
  "results": [
    {
      "id": 4,
      "name": "Black Panther (2018)",
      "category": "Marvel",
      "description": "T'Challa returns home to Wakanda to claim the throne and defend its vibranium legacy.",
      "score": 0.68,
      "raw_score": 10.62,
      "explanation": {
        "matched_terms": ["wakanda", "vibranium"],
        "matched_fields": ["description", "content"],
        "field_contributions": {
          "name": 0.0,
          "description": 7.12,
          "category": 0.0,
          "content": 3.50
        },
        "query_coverage": "2 of 2 key terms matched",
        "snippet": "Powered by the Heart-Shaped Herb and a kinetic vibranium suit engineered by his sister Shuri...",
        "summary": "Matched 'wakanda' and 'vibranium' in description and content (2 of 2 key terms matched)."
      }
    }
  ]
}
```

### Standardized Error Envelope (`400`, `404`, `409`, `422`, `503`)

```json
{
  "error": {
    "code": "DUPLICATE_DOCUMENT",
    "message": "A document named 'Black Panther (2018)' already exists in category 'Marvel'.",
    "details": {
      "reason": "exact_name_category_match",
      "conflicting_document_id": 4,
      "conflicting_name": "Black Panther (2018)"
    }
  }
}
```

| Edge Case | HTTP Status | Error Code / Behavior |
|---|---|---|
| Empty / whitespace query (`""`, `"   "`) | `400` | `EMPTY_QUERY` |
| Very short query (`< 2` alphanumeric chars, e.g. `"a"`, `"?"`) | `400` | `QUERY_TOO_SHORT` |
| Stopword-only query (`"at"`, `"is it the"`, `"Where can I find?"`) | `400` | `NO_MEANINGFUL_TERMS` |
| Valid 2-char query (`"DB"`, `"AI"`) or out-of-domain query | `200` | `results: []` with helpful `message` |
| Malformed / non-positive ID (`/documents/abc`, `/documents/0`) | `422` | `VALIDATION_ERROR` |
| Non-existent ID (`/documents/999`) | `404` | `DOCUMENT_NOT_FOUND` |
| Missing/blank fields or empty `PATCH {}` | `422` | `VALIDATION_ERROR` |
| Exact `(name, category)` or TF-IDF near-duplicate | `409` | `DUPLICATE_DOCUMENT` |
| SQLite error / DB unavailable | `503` | `DATABASE_ERROR` |

---

## 5. Search, Preprocessing & Hybrid Ranking Approach

1. **Shared NLP Preprocessing (`app/search/preprocessor.py`):**
   - Unicode NFKC normalization → lowercase → hyphen/underscore/slash splitting → regex alphanumeric tokenization (`[a-z0-9]+`).
   - Curated English stopword removal; natural-language mode (`/documents/query`) also strips conversational question scaffolding (`where`, `find`, `information`, `explain`, `tell`, `please`, etc.) while preserving domain terms.
   - `nltk.SnowballStemmer("english")` applied identically to documents and BM25 queries, while **the raw original query** is passed to `SentenceTransformerEmbedder` to preserve full sentence context.
2. **Per-Field Weighted BM25 (`app/search/bm25_engine.py`):**
   - Separate `BM25Okapi` indexes for `name` (`3.0`), `description` (`2.0`), `category` (`1.5`), and `content` (`1.0`).
   - Asymptotic bounded normalization: $\text{bm25\_score} = \frac{\text{raw\_score}}{\text{raw\_score} + k}$ ($k = 5.0$).
3. **Dense Semantic Retrieval (`app/search/embedder.py`, `app/search/hybrid_engine.py`):**
   - Embeds `"{name}. Category: {category}. {description} {content}"` with `all-MiniLM-L6-v2` (384-d L2-normalized `float32`), persisted in SQLite `document_embeddings` and queried via in-memory NumPy matrix dot product.
4. **Gated Weighted Score Fusion (`hybrid` default, plus `keyword` and `semantic` modes):**
   - **Candidate Gate:** Only documents passing `bm25_score >= min_score_threshold` (`0.10`) **OR** `semantic_score >= min_semantic_threshold` (`0.28`) are eligible—preventing dense cosine noise on out-of-domain queries.
   - **Fusion:** $\text{score} = \alpha \cdot \text{bm25\_score} + (1 - \alpha) \cdot \text{semantic\_score}$ ($\alpha = 0.50$).
5. **In-Memory Index & Embedding Sync (`app/services/search_service.py`):**
   - Warmed during FastAPI `lifespan` startup (auto-backfilling any missing/stale SQLite embeddings); any `POST`, `PATCH`, or `DELETE` in `DocumentService` invalidates the index via callback and the next search refreshes it under an `RLock`.
6. **Hybrid Explainability (`app/search/explainer.py`):**
   - Emits `bm25_score`, `semantic_score`, `retrieval_signals` (`lexical_bm25`, `semantic_embedding`), `matched_terms`, `matched_fields`, `field_contributions`, `query_coverage`, `snippet`, and `summary`. When a document matches purely semantically with zero keyword overlap, the explainer picks the single highest-cosine matching sentence from `description + content` as the evidence snippet.

---

## 6. How to Run the Application

### 1. Setup Environment

```powershell
# Clone / open workspace
cd D:\DocManager

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# (Optional) Copy environment template
Copy-Item .env.example .env
```

### 2. Seed Sample Data (15 Documents)

```powershell
python -m data.seed
```

### 3. Run the FastAPI Backend

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Run the Streamlit Frontend (in a second terminal)

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```

### 5. Run Tests & IR Quality Evaluation

```powershell
# Full unit, integration, and benchmark regression suite
pytest -v

# Standalone IR evaluation report (Precision@K, Recall@K, MRR, nDCG@K)
python -m eval.evaluate
```

Latest verified side-by-side benchmark metrics across 12 positive queries (single-target, multi-doc graded, and semantic paraphrase) + 4 negative queries (`python -m eval.evaluate`):

| Mode | Mean P@1 | Mean P@3 | Mean R@5 | MRR | Mean nDCG@5 | Semantic Slice MRR | Negative FP |
|---|---|---|---|---|---|---|---|
| `keyword` (BM25 only) | `0.9167` | `0.5000` | `1.0000` | `0.9583` | `0.9652` | `0.8750` | `0/4` (`0.00%`) |
| `semantic` (Dense only) | `1.0000` | `0.5000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0/4` (`0.00%`) |
| `hybrid` (BM25 + Semantic) | `1.0000` | `0.5000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0/4` (`0.00%`) |

*(Note: 8 of the 12 positive queries have 1 relevant document, which caps fixed-cutoff `Precision@3` at `0.33` for those queries.)*
Latest verified benchmark metrics on the 15-document dataset (`python -m eval.evaluate`):
- **Mean Precision@1:** `1.0000`
- **Mean Precision@3:** `0.5833` *(4 of 8 queries are single-target queries where max fixed P@3 is `0.33`; multi-doc queries scored `0.67–1.00`)*
- **Mean Recall@5:** `1.0000`
- **MRR:** `1.0000`
- **Mean nDCG@5:** `0.9939`
- **Negative Queries:** `0 / 4` false positives (`0.00%`)

---

## 7. Key Assumptions

- Documents are plain-text records fitting comfortably in SQLite and in-memory BM25 indexes (hundreds to low thousands of documents).
- Single-node deployment without authentication or multi-tenant isolation (explicitly out of assignment scope).
- Duplicate prevention applies within the same normalized `category`; documents with the same `name` in different categories are permitted.
- Minimum query length is `2` alphanumeric characters, enabling short technical terms like `"DB"` and `"AI"` while rejecting single-character noise like `"a"` or `"?"`.

---

## 8. Known Limitations

- **Single-Passage Truncation on Long Documents:** `all-MiniLM-L6-v2` truncates inputs beyond 256 wordpiece tokens; placing `name`, `category`, and `description` first preserves high-signal metadata, while long multi-page documents would benefit from chunking.
- **In-Memory Linear Vector & BM25 Rebuild:** Any document mutation rebuilds the BM25 index and reloads the `(N, 384)` NumPy matrix on the next search—fast (`< 5 ms`) for hundreds/low thousands of documents, though very large corpora (`100k+`) would require an ANN index (`pgvector`/Qdrant) and incremental updates.
- **English-Only Preprocessing:** Curated stopwords, `SnowballStemmer("english")`, and `all-MiniLM-L6-v2` assume English text.

---

## 9. Future Improvements

With additional development time, the modular architecture supports adding:
1. **Heterogeneous File Ingestion & Passage Chunking:** Add PDF/DOCX extraction, `doc_type`/`metadata` migrations, and sliding-window passage chunking (`MaxSim` aggregation).
2. **Cross-Encoder Reranking:** Rescore the top-K hybrid candidates with a cross-encoder for high-precision multi-clause Q&A.
3. **Persistent Vector Database / Horizontal Scaling:** Migrate SQLite + NumPy scan to PostgreSQL (`pgvector` + FTS) for multi-worker concurrency and ANN indexing.
4. **LLM-Assisted Query Rewriting / Grounded Summarization:** Optional query decomposition and multi-document answer synthesis.
