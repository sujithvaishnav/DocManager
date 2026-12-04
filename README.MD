# Document Intelligence & Search System

An explainable, modular **Document Intelligence & Search System** built with **FastAPI**, **SQLite**, **NLTK**, **`rank-bm25`**, and **Streamlit**. Users can store and manage documents, search by keywords, submit natural-language questions, inspect ranked results with per-field relevance explanations, and open full documents through a clean web UI.

---

## 1. Technology Stack & Rationale

| Component | Technology | Why Selected & Trade-Offs |
|---|---|---|
| **Language** | Python 3.12 | Fast iteration across web APIs, NLP preprocessing, IR scoring, and Streamlit UI in one unified ecosystem. |
| **Backend API** | FastAPI + Pydantic v2 | Strong boundary validation, clean dependency injection, automatic OpenAPI docs (`/docs`), and centralized exception handling. |
| **Database** | SQLite (`sqlite3`) | Zero external server/Docker setup for evaluators, fast isolated temporary DBs in `pytest`, and transparent SQL/constraint behavior. Easily swappable behind `DocumentRepository` (trade-off: lower multi-writer concurrency than PostgreSQL). |
| **Retrieval Engine** | `rank-bm25` (`BM25Okapi`) | Industry-standard probabilistic lexical ranking with term-frequency saturation and length normalization, zero ML model downloads, and sub-millisecond in-memory latency. |
| **NLP Preprocessing** | Regex tokenizer + `nltk.SnowballStemmer` + built-in stopwords | Pure-Python stemming without runtime NLTK corpus download failures (`punkt_tab`/`wordnet`), applied identically to documents and queries. |
| **Duplicate Guard** | SQLite `UNIQUE` + TF-IDF Cosine Similarity | Atomic `(name, category)` uniqueness plus bounded `[0, 1]` symmetric TF-IDF cosine check on `name + description` within the same category to catch near-duplicates. |
| **Frontend** | Streamlit + `httpx` | Pure-Python UI communicating strictly over HTTP with FastAPI—prioritizes functionality, score/explanation inspection, and clean client–server decoupling over visual polish. |
| **Testing & Eval** | `pytest` + `TestClient` + custom IR metrics | Fast isolated unit/integration tests plus offline `Precision@K`, `Recall@K`, `MRR`, and `nDCG@K` benchmarks. |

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
|    app/services/duplicate_checker |sync |   app/search/preprocessor.py  |
|  - Server UTC timestamps          |     |   app/search/bm25_engine.py   |
|  - Exact + TF-IDF duplicate guard |     |   app/search/explainer.py     |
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
│   ├── search/                  # TextPreprocessor, BM25SearchEngine, RelevanceExplanation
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
```

- **Strict relational columns** keep the v1 schema clean and aligned with assignment fields.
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
| `GET` | `/documents/search` | Keyword search (`?q=...&limit=10`) | `200 OK` |
| `POST` | `/documents/query` | Natural-language question retrieval (`{"query": "...", "limit": 10}`) | `200 OK` |
| `GET` | `/documents/{doc_id}` | Retrieve full document by positive integer ID | `200 OK` |
| `PATCH` | `/documents/{doc_id}` | Partially update document (`>= 1` field required) | `200 OK` |
| `DELETE` | `/documents/{doc_id}` | Delete document by ID | `200 OK` |

### Example: Keyword Search (`GET /documents/search?q=database+design`)

```json
{
  "query": "database design",
  "query_type": "keyword",
  "interpreted_terms": ["database", "design"],
  "total_results": 2,
  "message": "Found 2 relevant documents.",
  "results": [
    {
      "id": 1,
      "name": "Database Design and Normalization Guide",
      "category": "Databases",
      "description": "Core principles of relational database design, entity modeling, and normal forms.",
      "score": 0.72,
      "raw_score": 12.86,
      "explanation": {
        "matched_terms": ["database", "design"],
        "matched_fields": ["name", "description", "category", "content"],
        "field_contributions": {
          "name": 6.45,
          "description": 4.12,
          "category": 1.18,
          "content": 1.11
        },
        "query_coverage": "2 of 2 key terms matched",
        "snippet": "Good database design starts by identifying core entities...",
        "summary": "Matched 'database' and 'design' in name, description, category, and content (2 of 2 key terms matched)."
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
    "message": "A document named 'Database Design and Normalization Guide' already exists in category 'Databases'.",
    "details": {
      "reason": "exact_name_category_match",
      "conflicting_document_id": 1,
      "conflicting_name": "Database Design and Normalization Guide"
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

## 5. Search, Preprocessing & Ranking Approach

1. **Shared NLP Preprocessing (`app/search/preprocessor.py`):**
   - Unicode NFKC normalization → lowercase → hyphen/underscore/slash splitting (`B-Tree` → `b`, `tree`) → regex alphanumeric tokenization (`[a-z0-9]+`).
   - Curated English stopword removal; natural-language mode (`/documents/query`) also strips conversational question scaffolding (`where`, `find`, `information`, `explain`, `tell`, `please`, etc.) while preserving domain terms (`search`, `document`, `guide`).
   - `nltk.SnowballStemmer("english")` applied identically to documents and queries while retaining original surface words for readable explanations.
2. **Per-Field Weighted BM25 (`app/search/bm25_engine.py`):**
   - Separate `BM25Okapi` indexes for `name` (`3.0`), `description` (`2.0`), `category` (`1.5`), and `content` (`1.0`).
   - Negative per-field BM25 scores (which `rank-bm25` can produce on tiny corpora or ubiquitous terms) are clamped to `0.0`, and tiny corpora (`<= 2` docs) receive a positive IDF floor so matches remain scoreable.
   - **Asymptotic Bounded Normalization:**
     $$\text{score} = \frac{\text{raw\_score}}{\text{raw\_score} + k} \quad (k = 5.0)$$
     Unlike naive `score / max_score`, this preserves exact rank order without inflating weak accidental matches to `1.0` and keeps `min_score_threshold` (`0.10`) meaningful.
3. **In-Memory Index Synchronization:**
   - Warmed during FastAPI `lifespan` startup; any `POST`, `PATCH`, or `DELETE` in `DocumentService` invalidates the index via callback, and the next search lazily rebuilds it under an `RLock`.
4. **Explainability (`app/search/explainer.py`):**
   - Emits `matched_terms`, `matched_fields`, per-field `field_contributions`, `query_coverage`, centered `content` `snippet`, and a plain-English `summary`.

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

- **Lexical Matching Only (v1):** Queries that share zero stemmed words with a document (pure synonyms or paraphrases such as *"lookup acceleration"* vs. *"B-Tree indexing"*) will not match in v1.
- **Broad Single-Term Overlap:** A generic term appearing in another document's title (e.g., `"design"` in `"RESTful API Design Principles"` when searching `"database design"`) can appear as a lower-ranked partial hit due to `name` field weighting.
- **Full Index Rebuild on Mutation:** Any document write marks the in-memory BM25 index dirty and rebuilds all 4 field indexes on the next search—fast (`<5 ms`) for small corpora, but not incremental for 100k+ documents.
- **English-Only Preprocessing:** Curated stopwords and `SnowballStemmer("english")` assume English content.

---

## 9. Future Improvements

With additional development time, the modular architecture supports adding:
1. **Hybrid Retrieval (BM25 + Dense Embeddings + Reciprocal Rank Fusion):** Plug a bi-encoder vector retriever alongside `BM25SearchEngine` via the `Retriever` protocol to capture semantic synonyms while preserving exact lexical matches.
2. **Heterogeneous File Ingestion & Chunking:** Add PDF/DOCX extraction, a `doc_type` + `metadata` schema migration, and passage-level chunking for long documents.
3. **Incremental / Persistent Search Index:** Migrate to PostgreSQL (`pgvector` + FTS) or a dedicated search engine for multi-worker horizontal scaling and incremental document indexing.
4. **LLM-Assisted Query Expansion / Highlighted Snippets:** Optional query rewriting and richer phrase-level match highlighting in the UI.
