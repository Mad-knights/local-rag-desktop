# Personal Local AI RAG MODEL

![Platform](https://img.shields.io/badge/platform-Windows-blue)
![Python](https://img.shields.io/badge/python-3.x-blue)
![GUI](https://img.shields.io/badge/GUI-PySide6-green)
![LLM](https://img.shields.io/badge/LLM-Ollama%20(local)-orange)
![Tests](https://img.shields.io/badge/tests-200%2F200%20passing-brightgreen)

**`local-rag-desktop`** is a native Windows desktop application for working with local PDF books and documents through a fully local **Retrieval-Augmented Generation (RAG)** pipeline.

PDFs are validated, parsed, chunked, embedded and indexed on the user's machine. Questions are answered by a local LLM served through **Ollama**, using only the passages retrieved from the imported documents. Every answer carries page citations that are checked against stored metadata, and each citation can be opened in a built-in viewer at the exact supporting PDF page.

> **Your documents stay on your machine, and the AI works locally with them.**

---

## Table of Contents

1. [Overview](#overview)
2. [Why This Project?](#why-this-project)
3. [Key Features](#key-features)
4. [Application Preview](#application-preview)
5. [System Architecture](#system-architecture)
6. [RAG Pipeline](#rag-pipeline)
7. [Vector Search](#vector-search)
8. [Hybrid Retrieval](#hybrid-retrieval)
9. [Query Understanding](#query-understanding)
10. [Reranking](#reranking)
11. [Context Construction and Prompting](#context-construction-and-prompting)
12. [Grounding and Citation Verification](#grounding-and-citation-verification)
13. [Conversation Memory](#conversation-memory)
14. [Learning Features](#learning-features)
15. [PDF Source Viewer](#pdf-source-viewer)
16. [Performance and Optimization](#performance-and-optimization)
17. [Application Stabilization](#application-stabilization)
18. [Technology Stack](#technology-stack)
19. [Project Structure](#project-structure)
20. [Installation](#installation)
21. [Local AI / Ollama Setup](#local-ai--ollama-setup)
22. [Data and Storage](#data-and-storage)
23. [Design Decisions](#design-decisions)
24. [Security / Privacy Model](#security--privacy-model)
25. [Limitations](#limitations)
26. [Future Improvements](#future-improvements)
27. [Testing](#testing)
28. [Development Phases](#development-phases)
29. [Example End-to-End Workflow](#example-end-to-end-workflow)
30. [Closing Note](#closing-note)

---

## Overview

Asking an LLM questions about a large book or document is harder than it first appears:

- The model has usually never seen the document, so it cannot answer from its own knowledge.
- A book is far larger than a typical context window, so it cannot simply be pasted into the prompt.
- Only the relevant passages should be supplied, which means they must be **retrieved** first.
- Even with retrieved passages, a model can produce claims the text does not support.
- A reader needs a practical way to check where an answer came from.

This project addresses these problems with a local RAG architecture. PDFs are converted into page-aware chunks, embedded locally, and indexed for both semantic and keyword search. At question time the system retrieves candidate passages, fuses and optionally reranks them, builds a token-budgeted prompt, and asks a local Ollama model to answer from that evidence only. Citations in the answer are then validated against SQLite metadata rather than trusted as generated, and each one links back to the original PDF page.

---

## Why This Project?

The project exists for a few connected reasons:

- **Privacy and document ownership.** Books, notes and papers often should not be uploaded to a third-party service just to be queried.
- **Offline operation.** After the one-time download of the embedding model, the core workflow does not depend on network access or cloud AI APIs.
- **Source-grounded answers.** A useful study tool must show *where* an answer came from, not only produce fluent text.
- **Engineering depth.** Rather than calling a hosted "chat with your PDF" API, the goal was to implement and understand the whole pipeline: validation, extraction, chunking, embeddings, vector and lexical indexing, fusion, prompting, citation checking, memory and a native UI.

---

## Key Features

### Document Management
- Local PDF import with multi-select file dialog
- Five-step PDF validation
- Collision-safe local storage and duplicate filename detection
- Book metadata management in SQLite
- Integrated PDF viewer
- Extracted text inspection
- Text chunk inspection

### Retrieval-Augmented Generation
- Page-aware text extraction
- Configurable chunking (default ~800-token target, 150-token overlap)
- Local embeddings (`all-MiniLM-L6-v2`)
- FAISS vector search
- SQLite FTS5 lexical search with BM25 ranking
- Hybrid, dense-only and lexical-only retrieval modes
- Reciprocal Rank Fusion (RRF)
- Optional local cross-encoder reranking
- Query intent analysis and query decomposition
- Context construction with token budgeting

### Grounding and Citations
- Source-aware prompts with deterministic identifiers (`[S1]`, `[S2]`, …)
- Deterministic citation generation from SQLite metadata
- Citation validation and grounding verification
- Verified PDF page references
- Direct page navigation
- Source excerpt inspection

### Conversation Intelligence
- Persistent conversation history
- Structured conversation memory
- Entity tracking
- Pronoun and follow-up resolution
- Multi-entity comparison handling
- Step-reference resolution
- Topic-shift detection
- Rolling summaries
- Memory token budgeting

### AI Learning Tools
- Book summaries (topic, page range, chapter)
- Concept explanations in five styles
- Interactive MCQs with difficulty levels
- Quiz scoring and review

### Diagnostics
- RAG diagnostic trace
- Retrieval inspection
- Memory inspection
- PDF source inspection
- Vector index statistics
- Vector index rebuild

---

## Application Preview

Screenshots of the running desktop application.

<p align="center">
  <img width="900" alt="Application screenshot 1" src="https://github.com/user-attachments/assets/9042be71-c220-488b-9bf3-624cb7132321" />
</p>
<p align="center"><em>Desktop application interface (screenshot 1).</em></p>

<p align="center">
  <img width="900" alt="Application screenshot 2" src="https://github.com/user-attachments/assets/1fb646c5-2955-48af-bb8a-1fdab1deb531" />
</p>
<p align="center"><em>Desktop application interface (screenshot 2).</em></p>

---

## System Architecture

The system has two flows: an **ingestion flow** that runs when a book is imported, and a **query flow** that runs for every question.

```text
                    INGESTION FLOW

PDF Document
     │
     ▼
PDF Validation & Local Storage
     │
     ▼
Page-by-Page Text Extraction
     │
     ▼
Page-Aware Chunking ─────────────► SQLite (pages, chunks, FTS5)
     │
     ▼
Local Embedding Generation
     │
     ▼
FAISS Vector Index ──────────────► SQLite Metadata (chunk_id ↔ vector ID)


                      QUERY FLOW

User Query
     │
     ▼
Query Understanding ─────────────► Intent / Page / Chapter Analysis
     │
     ▼
Hybrid Retrieval
     ├── FAISS Dense Search
     └── SQLite FTS5 / BM25
     │
     ▼
Reciprocal Rank Fusion (k = 60)
     │
     ▼
Optional Cross-Encoder Reranking
     │
     ▼
Context Construction
     ├── Conversation Memory (interpretation only)
     ├── Token Budget
     └── Retrieved Document Evidence
     │
     ▼
Grounded Prompt
     │
     ▼
Local Ollama LLM
     │
     ▼
Answer + Verified Citations
     │
     ▼
PDF Source Page Viewer
```

**Ingestion stages.** A PDF is validated and copied into local storage, text is extracted per page, and the text is split into page-aware chunks stored in SQLite. Chunks are embedded locally, and the vectors are added to a FAISS index keyed by SQLite chunk ID.

**Query stages.** The question is analysed for intent and page/chapter constraints, then retrieved by both dense and lexical search. The two ranked lists are fused with RRF and optionally reranked. The surviving chunks are assembled into a token-budgeted prompt alongside conversation memory, and the local LLM generates the answer. Source references are then validated against SQLite and linked to the PDF viewer.

---

## RAG Pipeline

### 1. PDF Validation

Every imported file passes five checks before it is stored:

1. **File extension** is `.pdf`.
2. **Existence and readability** of the file.
3. **File size** between 100 B and 500 MB.
4. **`%PDF-` magic bytes** at the start of the file.
5. **PyMuPDF structural validation**, confirming the document actually opens.

Validated PDFs are copied into the local `data/books/` directory using collision-safe names, and metadata is recorded in SQLite.

### 2. Text Extraction

`PdfTextExtractor` reads the document **page by page** and:

- preserves **1-based page numbers**,
- keeps **paragraph boundaries**,
- handles **empty pages** without failing,
- handles **per-page errors** so one bad page does not abort the book,
- caches extracted pages in SQLite (`book_pages`) to avoid re-extraction.

Extraction runs in a `QThread` worker (`PdfExtractionWorker`) with live progress in the status bar, so the GUI stays responsive.

### 3. Page-Aware Chunking

`TextChunker` splits page text with a default **target of ~800 tokens** and **150 tokens of overlap** (configurable through `ChunkConfig`). Paragraphs are kept together where possible, and oversized paragraphs are split on sentence boundaries.

Page information is retained because it is what makes citations possible later. Each chunk records:

| Field | Meaning |
|---|---|
| `book_id` | Owning book |
| `start_page` / `end_page` | Page span covered by the chunk |
| `chunk_index` | Position within the book |
| `chunk_text` | The chunk content |
| `token_count` | Token count of the chunk |

Chunks are stored in `book_chunks` with a foreign key and `ON DELETE CASCADE` to `books`. Chunking also runs in a background worker (`ChunkingWorker`).

### 4. Local Embeddings

Embeddings use **`sentence-transformers/all-MiniLM-L6-v2`**:

- **384-dimensional** vectors,
- **mean pooling** over token embeddings,
- **L2 normalization** of the output,
- model downloaded once into `data/models/`, then loaded offline from disk,
- configurable model name, device (default `cpu`) and batch size (default 16),
- vectors stored as raw `float32` BLOBs (1536 bytes each) in `chunk_embeddings`,
- **incremental and resumable** processing: only chunks without embeddings are computed, and interrupted runs resume.

Embeddings are generated locally and stored locally, so no external embedding API is involved. The default device is CPU so that GPU memory remains available to the Ollama LLM.

---

## Vector Search

Dense search uses **`faiss-cpu`** with an **`IndexIDMap2`** wrapping **`IndexFlatIP(384)`**.

- Embeddings are L2-normalized, so inner product equals **cosine similarity**.
- SQLite `chunk_id` values (64-bit integers) are used **directly as FAISS vector IDs**, giving a one-to-one mapping without duplicating chunk text in the vector store.
- The index is persisted as `index.faiss` plus `index_metadata.json` under `data/vectorstore/<model_name>/`, written atomically, with detection of corrupted index files.
- Vectors are validated before insertion: `float32` type, 384 dimensions, no NaN/Inf values, and ID deduplication.
- `VectorIndexManager.search_similar_chunks` returns `SearchResult` objects combining similarity scores with book title, author, page range, chunk text and chunk index.
- Deleting a book removes its chunk vector IDs from the FAISS index before the SQLite rows are deleted, keeping the two stores in sync.

**Why FAISS rather than a vector database server?** This is a single-user desktop application. FAISS runs in-process, needs no daemon or network service, and needs no GPU. Exact flat search is simple and predictable at the scale of a personal library.

---

## Hybrid Retrieval

Semantic search alone can miss exact terms, names, identifiers and technical keywords. Lexical search alone misses paraphrases. The project combines both.

### Dense Retrieval
FAISS similarity search over chunk embeddings.

### Lexical Retrieval
SQLite **FTS5** (virtual table `book_chunks_fts`, an external-content table over `book_chunks`) with **BM25** ranking. Synchronization triggers (`AFTER INSERT`, `AFTER DELETE`, `AFTER UPDATE`) keep the index current. User queries are sanitized (quotes, punctuation, boolean operators) before reaching FTS5.

### Fusion
The two ranked lists are merged with **Reciprocal Rank Fusion**:

```text
RRF score = Σ 1 / (k + rank)        with k = 60
```

RRF uses ranks rather than raw scores, so the incompatible scales of cosine similarity and BM25 do not need to be normalized against each other.

`HybridRetriever` supports **Hybrid**, **Dense Only** and **Lexical Only** modes, and can fuse multiple ranked lists when a query is decomposed into sub-queries. The true dense cosine similarity is preserved in `SearchResult.dense_score` through the fusion step.

---

## Query Understanding

Not every question is handled the same way. `QueryUnderstanding` is deterministic (rule-based, no extra LLM call) and classifies each query into one of these intents:

| Intent | Typical use |
|---|---|
| `FACTUAL` | Specific facts or definitions |
| `CONCEPTUAL` | Explanations of ideas |
| `COMPARISON` | "X vs Y" style questions |
| `SUMMARY` | Requests to summarize |
| `MULTI_HOP` | Questions spanning multiple pieces of evidence |
| `PAGE_OR_CHAPTER_SPECIFIC` | Queries restricted to pages or a chapter |
| `EXAMPLE_REQUEST` | Requests for examples |

It also provides:

- **Page range extraction** from patterns such as `page X`, `pages X-Y`.
- **Chapter detection** from patterns such as `chapter N`, supported by `ChapterDetector`, which reads the PDF outline via PyMuPDF `get_toc()` and falls back to heading patterns.
- **Comparative decomposition**: a question like "X vs Y" is split into sub-queries so each side is retrieved separately and the results fused.
- **Follow-up interpretation**: short follow-ups containing demonstrative pronouns are enriched with the prior conversation topic (see [Conversation Memory](#conversation-memory)).

---

## Reranking

An optional second-stage reranker, `LocalReranker`, rescoring candidates with the cross-encoder **`cross-encoder/ms-marco-MiniLM-L-6-v2`**.

- Runs on **CPU only**, leaving GPU memory for the Ollama LLM.
- **Lazy loaded**: the model is loaded only when reranking is first used.
- **Optional**: toggled from the chat interface.
- **Graceful fallback**: if the reranker is disabled or unavailable, the RRF ordering is used unchanged.

No benchmark is claimed here for how much reranking helps; its effect depends on the documents and queries.

---

## Context Construction and Prompting

`ContextBuilder` turns retrieved chunks into the evidence block placed in the prompt:

- **Deduplication** of overlapping excerpts.
- **Token budgeting** so the prompt stays inside the context window.
- **Boundary expansion**: when a chunk ends mid-sentence, adjacent neighbour chunks may be added, within the budget.
- **Relevant excerpts** are tagged with deterministic identifiers `[S1]`, `[S2]`, …
- **Conversation context** is added from structured memory.

`PromptBuilder` applies a strict system prompt requiring answers to be based on the supplied excerpts, plus structural guidance for the selected answer style (**Concise**, **Detailed**, **Beginner Friendly**, **Academic**).

The memory budget is allocated as follows:

| Component | Token budget |
|---|---|
| System prompt | 350 |
| Reserved generation | 512 |
| Document excerpts | 1500 |
| Conversation memory | 600 |

> **Design principle:** conversation memory helps interpret the user's question, but it is **never** treated as factual evidence from the book.

---

## Grounding and Citation Verification

Provenance is preserved end to end:

```text
Answer
   ↓
Retrieved Chunk
   ↓
SQLite Metadata
   ↓
PDF Page
   ↓
Original PDF
```

A citation is **not trusted merely because the LLM wrote it**. `SourceValidator` extracts the source references from the generated answer and validates them against the authoritative chunks in SQLite. Specifically, the system:

- uses **deterministic source identifiers** assigned before generation,
- **validates citations** against retrieved chunk metadata,
- **strips or flags hallucinated references**,
- computes **grounding scores** for the answer,
- builds **verified page references** from SQLite (`CitationManager`, `build_source_references`) rather than from model-written page numbers,
- **deduplicates sources**, merging multiple chunks from the same page into one entry while preserving multi-page ranges (e.g. `Pages 42–44`).

Each `SourceReference` records `book_id`, `book_title`, `pdf_path`, `page_start`, `page_end`, `chunk_id`, `chunk_text`, `relevance_score` and `file_available`. Clicking a citation opens the book at the corresponding page.

---

## Conversation Memory

### Conversation History
Messages and complete conversations are stored in SQLite (`conversations`, `conversation_messages`), including citation metadata, and restored across restarts.

### Structured Conversation Memory
Separately, `ConversationMemory` is stored per conversation (`conversation_memory`, with `ON DELETE CASCADE`) and tracks:

- the **current topic** and **previous topics**,
- **entities** with mention counts and recency,
- **source provenance** records (book titles, pages, chunk IDs),
- a **rolling summary** that is updated after each turn and can be rebuilt from stored messages (`rebuild_summary`).

### Follow-Up Resolution
`AdvancedFollowUpResolver` uses this state to interpret follow-ups:

- **Pronouns** (`it`, `this`, `that`, `they`, `the former`, `the latter`, …) are resolved against tracked entities and the current topic.
- **Comparisons** such as *"Which one is better for vision?"* are resolved across multiple tracked entities (e.g. "CNN vs Transformers").
- **Step references** such as *"Explain the second step."* are mapped to the corresponding numbered or bulleted step in the previous assistant response.
- **Topic-shift detection** recognises explicit transitions ("different topic", "now let's switch to…") and implicit domain changes with no keyword overlap, so earlier topics do not contaminate the new query.

`MemoryTokenManager` prunes older turns and truncates long summaries to respect the 600-token memory budget.

**Memory is never used as book evidence.** It influences how a query is interpreted and how the prompt is framed. All factual citations come from chunks retrieved in the current turn.

---

## Learning Features

All learning features run on current-turn hybrid retrieval and stay grounded in retrieved document content.

### Summaries
- **Scopes:** topic summaries, page-range summaries, chapter summaries.
- **Length:** Short (3–5 points), Medium (5–8 points), Detailed (8–15 points).
- Presented in `SummaryDialog` with a verified PDF source list and **View Page** buttons.

### Concept Explanations
Structured as an overview, steps or key concepts, and a key takeaway, in five styles:

| Style | Focus |
|---|---|
| Simple | Beginner-friendly, minimal jargon |
| Detailed | Technical walkthrough of mechanisms |
| Step-by-step | Numbered breakdown of a process |
| Example-based | Concrete examples supported by the book |
| Exam-oriented | Definitions, formulas, key distinctions |

### Interactive MCQs
- **5 / 10 / 15 / 20** questions and **Easy / Medium / Hard** difficulty.
- **Output validation:** exactly four options (A–D), exactly one valid correct option, and a non-empty explanation. Malformed items are discarded.
- **Duplicate detection** using token-level Jaccard similarity, with no extra LLM calls.
- **Three-stage flow:** setup, interactive quiz with instant feedback and explanation, and a results screen with score, accuracy and per-question review.
- Each question links to its **source page** in the PDF viewer.

---

## PDF Source Viewer

`PdfPageViewerDialog` (`app/gui/pdf_page_viewer.py`) lets the reader check an answer against the original page.

- **PyMuPDF rendering** converted to `QImage`/`QPixmap` on the CPU.
- **Page navigation:** previous, next and a direct page spinbox.
- **Zoom controls:** zoom in/out, 100%, **Fit Width** and **Fit Page**.
- **Page cache:** a bounded LRU cache of rendered pages.
- **Supporting excerpt:** the retrieved passage is shown alongside the page.
- **Error handling:** missing, moved or corrupted PDFs and out-of-range pages show in-dialog guidance instead of crashing.
- **Page numbering:** internal page indices are **0-based**, while displayed page numbers are **1-based**; the two are kept strictly separate to avoid off-by-one errors.

---

## Performance and Optimization

These changes were engineering decisions made after the core features worked:

- **SQLite configuration:** WAL mode with `PRAGMA synchronous = NORMAL`, `PRAGMA cache_size = -8000` (about 8 MB page cache) and `PRAGMA temp_store = MEMORY`.
- **Composite indexes:** `idx_book_pages_composite(book_id, page_number)` and `idx_book_chunks_composite(book_id, chunk_index)` for chunk hydration and page lookups.
- **Elimination of N+1 vector queries:** `VectorIndexManager.search_similar_chunks` now uses a single batch `get_chunks_with_metadata` query, reducing metadata lookups from roughly **25–75 individual queries per search to 1**.
- **FTS5 query optimization:** queries with no book filter read `book_chunks_fts.rowid` directly instead of joining `book_chunks`.
- **Bounded PDF pixmap cache:** the viewer cache is an LRU of **4 pages**, reducing RAM use during document navigation.
- **Filesystem stat caching:** `build_source_references` memoizes `Path.is_file()` across citations to avoid redundant OS calls.
- **Dense score preservation:** true cosine similarity is kept through RRF ranking for diagnostics.

---

## Application Stabilization

The latest phase focused on correctness and UI reliability:

- **Ollama thinking-token handling** for `qwen3.5:4b`: passing `think=False` and yielding tokens immediately; `generate_chat` issues direct `stream=False` requests.
- **Empty response prevention:** `ChatWorker` and `ChatWidget` validate assistant output, and empty generations raise an explicit error instead of saving an empty message.
- **Worker lifecycle improvements:** non-blocking graceful cancellation, state isolation and thread cleanup in `ChatWorker`.
- **Document workspace layout fixes:** the bottom composer input and ask button are wired up, and the composer hides in the AI Chat view to reclaim space.
- **Sidebar and control fixes:** the "AI & Model Settings" button and menu triggers work reliably.
- **Chat message auto-resizing:** dynamic height calculations in `ChatMessageWidget` fixed to stop text clipping on window resize.
- **Regression testing:** six new tests in `tests/test_phase13.py`; the full suite is at **200/200 passing**.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application language |
| PySide6 | Native desktop GUI |
| PyMuPDF | PDF validation, text extraction and page rendering |
| SQLite (incl. FTS5) | Local metadata, pages, chunks, embeddings, conversations, lexical search |
| FAISS CPU (`faiss-cpu`) | Dense vector indexing and similarity search |
| sentence-transformers model (`all-MiniLM-L6-v2`) | Local text embeddings |
| Ollama | Local LLM runtime |
| PyTorch | Tensor operations and model execution |
| Transformers | Tokenizer and transformer model loading |
| Qt `QThread` | Background workers for extraction, chunking, embedding, indexing and chat |
| `unittest` | Automated regression testing |

Python packages listed in the project's dependency table: `PySide6 ≥ 6.6.0`, `PyMuPDF 1.23.8`, `torch ≥ 2.1.0`, `transformers ≥ 4.35.0`, `faiss-cpu ≥ 1.7.4`. See `requirements.txt` for the authoritative list.

---

## Project Structure

```text
local-rag-desktop/
├── app/
│   ├── main.py                        # Application entry point
│   ├── ai/                            # Ollama manager, LLM client, prompt builder, learning service
│   ├── core/                          # AppConfig: paths, chunking, embedding, vectorstore, AI settings
│   ├── database/                      # SQLite connection, models, book & conversation repositories
│   ├── gui/                           # Main window, chat, PDF viewers, dialogs
│   ├── memory/                        # Conversation memory, follow-up resolver, token manager
│   ├── pdf/                           # Validation, storage, extraction, chunking, embeddings + workers
│   ├── rag/                           # FTS5, hybrid retrieval, query understanding, reranker,
│   │                                  # context builder, citations, source validation, pipeline
│   ├── vectorstore/                   # FAISS store, index manager, indexing worker
│   └── workers/                       # Chat worker (streaming RAG + memory updates)
├── tests/                             # Phase-specific regression tests (phases 1–13)
├── data/                              # Runtime data (books, models, vectorstore, library.db)
├── Documentation.txt
├── requirements.txt
└── README.md
```

| Package | Responsibility |
|---|---|
| `app/ai/` | Ollama detection and model queries, streaming chat client, grounded prompt builders, learning-feature coordination |
| `app/core/` | Central configuration (`AppConfig`) |
| `app/database/` | SQLite connection factory (WAL, foreign keys), dataclass models, repositories |
| `app/gui/` | PySide6 windows and dialogs: library, viewer, chat, diagnostics, memory, summary, explanation, quiz, settings |
| `app/memory/` | Structured conversation memory, follow-up resolution, rolling summaries, memory token budgeting |
| `app/pdf/` | PDF validation, storage, text extraction, chunking, embedding management and their background workers |
| `app/rag/` | Retrieval (dense, lexical, hybrid), query analysis, reranking, context building, citations, source validation, pipeline orchestration |
| `app/vectorstore/` | FAISS wrapper, index persistence and synchronization with SQLite |
| `app/workers/` | Non-blocking streaming chat worker |
| `tests/` | `unittest` regression suites, one file per development phase |

<details>
<summary>Detailed module listing</summary>

```text
app/ai/
  ai_errors.py            AI error hierarchy
  learning_models.py      SummaryResult, ExplanationResult, MCQ, MCQSet
  learning_service.py     Grounded learning features coordinator
  ollama_manager.py       Ollama detection, server and model management
  llm_client.py           Streaming chat client for Ollama (JSON mode supported)
  prompt_builder.py       Grounded system, summary, explanation and MCQ prompts

app/database/
  connection.py           open_connection() factory (WAL, foreign keys)
  models.py               BookRecord, BookPage, BookChunk, ChunkEmbedding
  book_repository.py      CRUD for books, pages, chunks, embeddings
  conversation_repository.py  CRUD for conversations and messages

app/gui/
  main_window.py          Library, viewer, extraction, indexing, chat, memory, learning tools
  pdf_viewer.py           PDF Reader, Extracted Text and Text Chunks tabs
  pdf_page_viewer.py      Source page viewer dialog
  chat_widget.py          AI chat workspace
  chat_message.py         Message bubble with citations, View Page, expandable excerpts
  summary_dialog.py       Summaries
  explanation_dialog.py   Concept explanations
  mcq_dialog.py           Interactive quiz
  conversation_memory_dialog.py  Memory and rolling summary inspector
  rag_diagnostics_dialog.py      RAG trace, memory trace, PDF source inspection
  model_settings_dialog.py       AI and retrieval configuration

app/memory/
  models.py               ConversationMemory, EntityRecord, SourceProvenanceRecord
  context_manager.py      ConversationContextManager
  follow_up_resolver.py   AdvancedFollowUpResolver
  token_manager.py        MemoryTokenManager, MemoryBudgetConfig

app/pdf/
  validator.py            PdfValidator
  storage.py              PdfStorage
  extractor.py            PdfTextExtractor
  worker.py               PdfExtractionWorker
  chunker.py              TextChunker, ChunkConfig
  chunking_worker.py      ChunkingWorker
  embedding_manager.py    LocalEmbeddingManager
  embedding_worker.py     EmbeddingWorker

app/rag/
  fts_indexer.py          FTS5 indexer, query sanitization, BM25
  hybrid_retriever.py     Dense + lexical retrieval with RRF
  query_understanding.py  Intent classification, page ranges, decomposition
  reranker.py             Cross-encoder reranker
  chapter_detector.py     TOC and heading-based chapter detection
  retriever.py            DocumentRetriever (filtered FAISS search)
  context_builder.py      Boundary expansion and token budgeting
  citation_manager.py     CitationManager, Citation
  source_reference.py     SourceReference, RAGResponse, build_source_references
  source_validator.py     Citation validation and grounding verification
  rag_pipeline.py         End-to-end orchestrator with diagnostic tracing

app/vectorstore/
  vector_errors.py        VectorStoreError hierarchy
  vector_config.py        VectorIndexConfig, IndexMetadata, SearchResult
  faiss_store.py          FaissVectorStore (IndexIDMap2 over IndexFlatIP)
  index_manager.py        VectorIndexManager (SQLite integration, search, sync)
  indexing_worker.py      IndexingWorker
```

</details>

---

## Installation

These steps target **Windows with PowerShell**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.main
```

1. `python -m venv .venv` creates an isolated virtual environment.
2. `Activate.ps1` activates it for the current shell.
3. `pip install -r requirements.txt` installs the dependencies.
4. `python -m app.main` launches the desktop application.

On first use, the embedding model is downloaded once into `data/models/` and loaded from disk afterwards. Ollama must also be installed separately (see below).

---

## Local AI / Ollama Setup

Answer generation uses **Ollama** as the local LLM runtime.

- Ollama must be installed and available on the machine.
- The application detects the local Ollama installation and server, monitors its health, and lists installed models through the local API (`/api/tags`).
- Chat responses are streamed from Ollama's `/api/chat` endpoint.
- The model, temperature, context window, maximum generation tokens, top-k retrieval and similarity threshold are configurable in the **AI & Model Settings** dialog.
- LLM inference stays local: prompts containing document excerpts are sent only to the local Ollama server.

**Model note:** `qwen3.5:4b` was the model used in the current development environment, where Ollama models were stored in a custom directory via the `OLLAMA_MODELS` environment variable. It is not the only model the application can query; answer quality will vary with the model you choose.

---

## Data and Storage

```text
data/
├── books/          # Imported PDF files
├── models/         # Locally cached embedding model files
├── vectorstore/    # Persistent FAISS index and metadata
└── library.db      # SQLite database
```

| Location | Contents |
|---|---|
| `data/books/` | Validated, imported PDFs (created at runtime) |
| `data/models/` | Locally cached embedding model (created at runtime) |
| `data/vectorstore/<model_name>/` | `index.faiss` and `index_metadata.json` |
| `data/library.db` | Book metadata, extracted pages, chunks, embeddings, FTS5 index, conversations, messages and conversation memory |

Imported books, embeddings, vector indexes, metadata and conversations are all stored locally.

---

## Design Decisions

**Why SQLite?** The application is single-user and local. SQLite provides relational storage, transactions, foreign-key cascades and FTS5 lexical search without running a database server.

**Why FAISS CPU?** It offers efficient in-process vector search with no vector database daemon and no GPU allocation, which keeps GPU memory free for the LLM.

**Why hybrid retrieval?** Semantic similarity and lexical matching fail in different ways. Dense search handles paraphrase; BM25 handles exact names, keywords and phrases. RRF combines them without needing to reconcile their score scales.

**Why local embeddings?** To keep document text on the machine and keep the core pipeline usable offline.

**Why Ollama?** It provides local LLM inference with a simple local API, so document content does not need to be sent to a remote inference service.

**Why page-aware chunks?** Retaining page spans on every chunk preserves provenance, which is what makes citations and the source viewer possible.

**Why deterministic citation validation?** LLM-generated citations cannot be taken at face value. Checking them against SQLite metadata makes the page references verifiable rather than merely plausible.

---

## Security / Privacy Model

The application is designed around a **local-first architecture**, so document contents do not need to be uploaded to a cloud AI service for the core RAG workflow:

- imported documents remain on the local machine,
- embeddings and vector indexes remain local,
- SQLite data, including conversations, remains local,
- LLM inference runs through a local Ollama server,
- no cloud document-processing API is required by the core pipeline.

Network access is used for the one-time download of model files (for example, the embedding model and the Ollama model). This README makes no claim of absolute security or privacy; overall privacy still depends on the user's machine and configuration.

---

## Limitations

- Designed primarily for local **Windows** desktop use.
- Answer quality depends on the selected local LLM.
- Text extraction relies on **PyMuPDF**; OCR is not part of this version, so **scanned or image-heavy PDFs** may yield little or no text.
- Local inference speed depends on available CPU, GPU and RAM.
- Retrieval quality depends on chunking, embedding quality, query phrasing and the text available in the document.
- No formal retrieval or answer-quality benchmark has been run; the automated tests verify functional behaviour, not answer accuracy.

---

## Future Improvements

The following are **future possibilities**, not implemented features:

- OCR support for scanned or image-only PDFs
- Additional embedding model options
- Additional local LLM backends
- Retrieval evaluation benchmarks
- More advanced document parsing
- Better multilingual document handling
- More detailed performance profiling
- Packaging as a standalone Windows executable

---

## Testing

Run the full suite with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests are organized by development phase (`tests/test_phase*.py`, plus `test_gui_foundation.py`) and cover:

- GUI foundation
- PDF validation
- text extraction
- chunking
- embeddings
- FAISS indexing
- Ollama integration
- RAG retrieval
- conversation memory
- source references
- learning features
- performance optimizations
- stabilization

Current result: **200/200 tests passing.**

---

## Development Phases

| # | Phase | Main contribution |
|---|---|---|
| 1 | Desktop GUI Foundation | Native PySide6 window with menus, sidebar and status bar. |
| 2 | PDF Upload & Display | Five-step validation, local storage and SQLite book metadata. |
| 3 | PDF Text Extraction & Viewer | Page-by-page extraction in a background worker with an integrated viewer. |
| 4 | Page-Aware Chunking | Configurable chunks that retain book and page provenance. |
| 5 | Local Embeddings | Offline MiniLM embeddings stored as float32 BLOBs, resumable. |
| 6 | Vector Database Integration | FAISS index mapped one-to-one to SQLite chunk IDs. |
| 7 | Local LLM & RAG Chat | Ollama streaming chat with grounded prompts and persistent conversations. |
| 8 | Advanced RAG & Hybrid Retrieval | FTS5/BM25, RRF, query understanding, reranking and citation validation. |
| 9 | Conversation Memory | Structured memory, follow-up resolution and rolling summaries. |
| 10 | PDF Source References | Verified source references and a dedicated PDF page viewer. |
| 11 | AI Learning Features | Grounded summaries, explanations and interactive MCQs. |
| 12 | Performance & Memory Optimization | SQLite tuning, batch queries and bounded caches. |
| 13 | Application Stabilization | Ollama output fixes, worker lifecycle and UI layout repairs. |

---

## Example End-to-End Workflow

```text
 1. Import a PDF book
        ↓
 2. Validate and store the PDF
        ↓
 3. Extract page-level text
        ↓
 4. Generate page-aware chunks
        ↓
 5. Generate local embeddings
        ↓
 6. Build FAISS index
        ↓
 7. User asks a question
        ↓
 8. Query is analyzed
        ↓
 9. Dense + lexical retrieval
        ↓
10. Results are fused / reranked
        ↓
11. Relevant context is constructed
        ↓
12. Local Ollama model generates answer
        ↓
13. Citations are validated
        ↓
14. User can open the exact source page
```

---

## Closing Note

The project was built as an end-to-end exploration of how a local RAG system can combine document processing, retrieval, LLM inference, provenance tracking, and a native desktop interface into a single application. It touches desktop application development, local AI, retrieval architecture, vector search, NLP, database design, asynchronous processing, source verification, conversation memory, and AI-assisted learning.
