# local-rag-desktop
A desktop app that lets you ask questions about your PDF without ever going online. It finds the relevant pages, answers with citations. Runs on a local Ollama model.

# Personal Local AI Book Assistant

A native Windows desktop application for organizing local PDF books and interacting with their contents fully offline using Retrieval-Augmented Generation (RAG) and a local LLM.

---

## Current Development Phase

**Phase 13 — Application Stabilization & UI/UX Bug Resolution** 

---

## Implemented Functionality

### Phase 1 — Desktop GUI Foundation 
- Native PySide6 desktop window (`1200×760`, minimum `900×600`)
- Menu bar (`File`, `View`, `Tools`, `Help`), header, collapsible sidebar, status bar

### Phase 2 — PDF Upload & Display 
- Multi-select native Windows file dialog (`Ctrl+O` / sidebar button)
- 5-step PDF validation (extension, existence/readability, size 100 B–500 MB, `%PDF-` magic bytes, PyMuPDF structural check)
- Collision-safe local storage in `data/books/` and duplicate filename detection
- SQLite metadata persistence in `data/library.db`
- Add and remove books with confirmation dialog

### Phase 3 — PDF Text Extraction & Integrated PDF Viewer 
- **Page-by-Page Text Extraction** (`PdfTextExtractor`): extracts cleaned text with preserved 1-based page numbers and paragraph boundaries, handling empty pages and per-page errors gracefully
- **Background Processing** (`PdfExtractionWorker`): runs extraction in a `QThread` queue with live status-bar progress keeping the GUI responsive
- **Persistent Page Cache**: extracted pages are stored in SQLite (`book_pages` table), avoiding unnecessary reprocessing of already-extracted books
- **Integrated PDF Viewer** (`PdfViewerWidget`): native page rendering via PyMuPDF with Previous/Next/SpinBox navigation, zoom controls (`50%`–`300%`), and an **Extracted Text** tab

### Phase 4 — Page-Aware Text Chunking 
- **Configurable Chunk Parameters** (`ChunkConfig`): defaults to 800 tokens target chunk size with 150 tokens overlap
- **Page-Aware Boundary Tracking**: each chunk records its `book_id`, `start_page`, `end_page`, `chunk_index`, `chunk_text`, and `token_count`
- **Document Structure Preservation**: keeps paragraphs together, breaks oversized paragraphs by sentence boundaries without losing overlap
- **SQLite Storage & Cascade Deletion**: persisted in `book_chunks` table linked via foreign key (`ON DELETE CASCADE`) to `books`
- **Asynchronous Worker** (`ChunkingWorker`): background `QThread` processing with progress updates keeping the GUI completely responsive
- **Text Chunks Inspector Tab**: integrated viewer tab showing generated chunks with metadata and text

### Phase 5 — Local Embedding Generation 
- **Selected Model** (`sentence-transformers/all-MiniLM-L6-v2`): 384-dimensional dense vector embeddings with mean pooling and L2 normalization
- **100% Local & Offline Management** (`LocalEmbeddingManager`): downloads model once on initial setup to `data/models/` and loads offline from local disk thereafter
- **Configurable Model & Batching**: supports configurable model name, device (`cpu` default to preserve RTX 3050 VRAM for LLM inference), and conservative batch size (default 16)
- **Compact Float32 SQLite BLOB Storage**: persisted in `chunk_embeddings` table as raw binary `float32` buffers (1536 bytes per vector) with foreign key cascade deletion
- **Asynchronous Worker** (`EmbeddingWorker`): background `QThread` with live progress reporting (`X/Y chunks, Z remaining`)
- **Incremental & Resumable**: tracks unembedded chunks, automatically resumes interrupted runs, and prevents duplicate computations
- **GUI Integration**: sidebar badges show embedding count (`e:N`), manual "Generate Embeddings" / "Re-generate Embeddings" button, and status header indicators

### Phase 6 — Local Vector Database Integration 
- **Lightweight Native Indexing** (`faiss-cpu`): FAISS `IndexIDMap2` wrapping `IndexFlatIP(384)` for exact cosine similarity search without GPU VRAM overhead or background daemons
- **Deterministic 1-to-1 Mapping**: directly maps SQLite `chunk_id` (64-bit integer) to FAISS index vector IDs, eliminating redundant text duplication in the vectorstore
- **Atomic File Persistence**: persists `index.faiss` and `index_metadata.json` atomically under `data/vectorstore/<model_name>/` with corrupted index detection
- **Model Dimension Isolation**: enforces strict vector validation (float32 type, 384 dimensions, rejection of NaN/Inf, and ID deduplication)
- **Metadata-Enriched Search** (`VectorIndexManager.search_similar_chunks`): returns rich `SearchResult` objects combining cosine similarity scores with book title, author, start/end page numbers, chunk text, and chunk index
- **Automatic Deletion Synchronization**: removing a book in `MainWindow` automatically purges all associated chunk vector IDs from the FAISS index before removing SQLite records
- **Asynchronous Indexing** (`IndexingWorker`): background `QThread` pipeline with progress updates and cancellation support
- **GUI Controls & Tools**: "Index Vectors" button in document workspace, `Tools -> Rebuild Vector Index`, and `Tools -> Vector Index Statistics` menu dialogs

### Phase 7 — Local LLM Integration & RAG Chat Interface 
- **Local Ollama Runtime Integration** (`OllamaManager`): automatic installation detection, background server discovery and health monitoring, and local model queries (`/api/tags`).
- **Custom Model Storage Location**: models stored in `D:\OllamaModels` via `OLLAMA_MODELS` environment variable.
- **Progressive Streaming Response** (`LLMClient`): streams tokens from Ollama `/api/chat` progressively into chat bubbles with graceful cancellation support.
- **Document-Grounded Prompt Engineering** (`PromptBuilder`): strict system prompt enforcing answers strictly based on retrieved book excerpts, preventing hallucinations, and formatting source citations `[Book Title, Page X]`.
- **Scope-Filtered Retrieval** (`DocumentRetriever`): queries FAISS and filters results by single selected book, multiple books, or across the entire library.
- **Token-Budget Context Construction** (`ContextBuilder`): deduplicates overlapping excerpts and enforces token budget constraints to protect the LLM context window.
- **Authoritative Page Citations** (`CitationManager` & `CitationPillButton`): generates verified citations directly from SQLite metadata (not LLM hallucinated page numbers). Clicking a citation badge immediately opens the book in the PDF viewer and jumps to that page.
- **Native PySide6 Chat Workspace** (`ChatWidget`, `ChatMessageWidget`): scrollable conversation history, markdown text rendering, scope selector, model status indicator, and Enter to send / Shift+Enter for newlines.
- **Non-Blocking Background Worker** (`ChatWorker`): runs query embedding, FAISS retrieval, and Ollama inference outside the GUI thread via Qt signals (`token_received`, `retrieval_completed`, `generation_finished`).
- **Persistent Conversation Threads** (`ConversationRepository`): stores conversations and message histories with citation metadata in SQLite (`conversations` and `conversation_messages` tables), restoring previous chats across app restarts.
- **AI Settings Dialog** (`ModelSettingsDialog`): user configuration of selected model, temperature, context window, max generation tokens, top-k retrieval, and similarity threshold.

### Phase 8 — Advanced RAG & Intelligent Book Question Answering 
- **SQLite FTS5 Lexical Search & BM25 Ranking** (`FTSIndexer`): external-content virtual table `book_chunks_fts` referencing `book_chunks(id, chunk_text)` with automated SQLite synchronization triggers (`AFTER INSERT`, `AFTER DELETE`, `AFTER UPDATE`) and query sanitization (phrase quotes, punctuation, boolean escape).
- **Hybrid Retrieval & Reciprocal Rank Fusion (RRF)** (`HybridRetriever`): combines FAISS dense cosine similarity and FTS5 BM25 lexical search using scale-free Reciprocal Rank Fusion ($k=60$). Supports Hybrid, Dense Only, and Lexical Only modes with multi-list fusion across sub-queries.
- **Intelligent Query Understanding** (`QueryUnderstanding`):
  - Deterministic multi-intent classification: `FACTUAL`, `CONCEPTUAL`, `COMPARISON`, `SUMMARY`, `MULTI_HOP`, `PAGE_OR_CHAPTER_SPECIFIC`, and `EXAMPLE_REQUEST`.
  - Page-range and chapter parser (`pages X-Y`, `page X`, `chapter N`).
  - Single-pass sub-query decomposition for comparative questions (`X vs Y`).
  - Conversational anaphora resolution enriching short follow-up questions containing demonstrative pronouns with prior conversation topics.
- **Optional Local Cross-Encoder Reranking** (`LocalReranker`): CPU-only rescoring using `cross-encoder/ms-marco-MiniLM-L-6-v2` with lazy loading and graceful fallback to RRF ordering. Preserves all 4 GB GPU VRAM for the Ollama LLM.
- **Context Construction & Boundary Expansion** (`ContextBuilder`): conditional forward boundary expansion resolving truncated sentence boundaries with adjacent neighbor chunks within a strict token budget.
- **Chapter Outline Detection** (`ChapterDetector`): extracts book outline chapters from PyMuPDF `doc.get_toc()` with page heading regex fallback.
- **Adaptive Prompting & Deterministic Source Identifiers** (`PromptBuilder`): tags excerpts with `[S1]`, `[S2]` identifiers and provides tailored structural guidance for `Concise`, `Detailed`, `Beginner Friendly`, and `Academic` answer styles.
- **Deterministic Citation Validation & Grounding Verification** (`SourceValidator`): extracts and validates generated citations against authoritative SQLite chunks, strips or flags hallucinated references, and calculates answer grounding scores.
- **Enhanced Chat GUI & RAG Diagnostics Trace** (`ChatWidget`, `ChatMessageWidget`, `RagDiagnosticsDialog`):
  - Retrieval mode selector (Hybrid, Dense, Lexical).
  - Answer style selector (Detailed, Concise, Beginner, Academic).
  - Cross-Encoder reranker toggle checkbox.
  - Expandable source excerpt cards with jump-to-page buttons.
  - Live modal inspector (`Tools -> RAG Diagnostics Trace...` and chat toolbar button) presenting query analysis, RRF scores, candidate snippets, and citation verification metrics.

### Phase 9 — Conversation Memory & Context-Aware Follow-Up Intelligence 
- **Structured Persistent Conversation Memory** (`ConversationMemory`, `EntityRecord`, `SourceProvenanceRecord`):
  - Stored in SQLite `conversation_memory` table linked via foreign key (`ON DELETE CASCADE`) to `conversations`.
  - Complete data isolation across conversation threads with automatic cleanup upon conversation deletion.
  - Maintains active discussion topic, previous topics, extracted entities with mention counts/recency, and source provenance records (book titles, pages, chunk IDs).
- **Advanced Context-Aware Follow-Up Resolution** (`AdvancedFollowUpResolver`):
  - **Pronoun Resolution**: resolves anaphoric pronouns (`it`, `this`, `that`, `these`, `those`, `they`, `them`, `its`, `their`, `the former`, `the latter`) using conversation entities, current topic, and previous turn context.
  - **Comparative Multi-Entity Resolution**: identifies comparison queries (e.g. *"Which one is better for vision?"*) and resolves them across multiple tracked entities (e.g. *"CNN vs Transformers"*).
  - **Ordinal Step & Method References**: parses assistant responses for numbered/bulleted steps and maps queries like *"Explain the second step in more detail"* directly to the corresponding step content and topic.
  - **Subject-Change / Topic-Shift Detection**: detects both explicit transitions (*"Now let's switch to...", "different topic"*) and implicit technical domain shifts (zero keyword overlap) to prevent query contamination from earlier topics.
- **Rolling Conversation Summaries & Context Management** (`ConversationContextManager`):
  - Incrementally updates conversation state, topic continuity, entity mentions, and source provenance after each turn.
  - Generates compact, structured rolling summaries injected into system prompts without exceeding token limits.
  - Full memory rebuilding capability (`rebuild_summary`) from stored message history.
- **Token-Budget Memory Management** (`MemoryTokenManager`, `MemoryBudgetConfig`):
  - Allocates token ceilings across system prompt (350 tokens), question, reserved generation (512 tokens), document excerpts (1500 tokens), and conversational memory (600 tokens).
  - Intelligently prunes older turns and truncates long summaries to prevent LLM context exhaustion.
- **Seamless Phase 8 RAG Pipeline Integration**:
  - Memory guides query interpretation and prompt context without ever being treated as factual book evidence.
  - All factual citations remain strictly grounded in retrieved book chunks.
- **GUI Memory Controls & Diagnostic Inspector** (`ConversationMemoryDialog`, `ChatWidget`, `RagDiagnosticsDialog`):
  - Chat toolbar button: **Memory & Summary** opens modal inspector showing discussion focus, key entities, rolling summary, source provenance, and action buttons (*Rebuild Summary*, *Clear Memory*).
  - Menu item: `Tools -> Conversation Memory Summary...`.
  - Dedicated **Conversation Memory & Follow-up Trace** section in `RagDiagnosticsDialog`.

### Phase 10 — PDF References & Source Page Viewer 
- **Authoritative PDF Source References** (`SourceReference`, `RAGResponse`, `build_source_references`):
  - Preserves end-to-end provenance: `Answer -> Retrieved Chunk -> PDF Page -> Original PDF`.
  - Captures `book_id`, `book_title`, `pdf_path`, `page_start`, `page_end`, `chunk_id`, `chunk_text`, `relevance_score`, and `file_available`.
  - Strict deduplication: merges multiple chunks originating from the exact same page into a single source entry, while preserving multi-page ranges (e.g. `Pages 42–44`).
- **Dedicated PySide6 PDF Source Page Viewer** (`PdfPageViewerDialog` in `app/gui/pdf_page_viewer.py`):
  - Native PyMuPDF (`fitz`) visual page rendering converted to `QImage` / `QPixmap` on CPU (0 MB GPU VRAM used, preserving 4 GB VRAM for Ollama).
  - Strict separation between 0-based internal page index and 1-based human display page numbers to eliminate off-by-one errors.
  - Page navigation: `◀ Previous`, `Next ▶`, and direct `Page SpinBox` (`Page X / Y`).
  - Zoom controls: `Zoom -`, `100%`, `Zoom +`, `Fit Width`, and `Fit Page`.
  - In-memory pixmap cache (up to 16 pages) for instantaneous page transitions.
  - Top context card displaying the supporting excerpt text retrieved by RAG for side-by-side visual verification.
  - Robust error handling: missing, moved, corrupted PDFs, or out-of-range pages display clean in-dialog guidance without crashing.
- **Chat UI & RAG Diagnostics Integration**:
  - Chat message cards feature prominent blue `[View Page]` buttons alongside `Jump in App` buttons.
  - Modal RAG Diagnostics dialog (`Tools -> RAG Diagnostics Trace...`) features a live "PDF Source References" table showing availability and a dedicated `[Open Selected Page]` button.
  - Grounding preservation: source references strictly correspond to verified retrieved chunks for the current turn. Old conversation memory never fabricates unverified sources.

### Phase 11 — Additional AI Learning Features 
- **Document-Grounded Book Summaries** (`SummaryResult`, `build_summary_prompt`, `SummaryDialog`):
  - Strictly grounded bulleted takeaways derived from retrieved book chunks.
  - Supports length configurations: Short (3–5 points), Medium (5–8 points), and Detailed (8–15 points).
  - Supports summary scopes: Topic summaries, Page Range summaries, and Chapter summaries.
  - Dedicated `SummaryDialog` featuring topic input, length dropdown, background worker, and verified PDF source list with `[View Page]` buttons.
- **Pedagogical Concept Explanations** (`ExplanationResult`, `build_explanation_prompt`, `ExplanationDialog`):
  - Structured educational explanations featuring a high-level **Overview**, sequential **Steps / Key Concepts**, and an emphatic **Key Takeaway**.
  - Five distinct pedagogical explanation styles:
    - `Simple`: intuitive beginner-friendly analogies without unexplained jargon.
    - `Detailed`: thorough technical walkthrough covering inner principles and mechanisms.
    - `Step-by-step`: numbered sequential breakdown of algorithms or processes.
    - `Example-based`: concrete practical walkthroughs and examples supported by the book.
    - `Exam-oriented`: high-yield definitions, formulas, and critical distinctions.
  - Dedicated `ExplanationDialog` with style selection, structured visual cards, and verified source citations.
- **Interactive Practice MCQs & Knowledge Quizzes** (`MCQ`, `MCQSet`, `build_mcq_prompt`, `MCQDialog`):
  - Generates 5, 10, 15, or 20 multiple choice questions strictly grounded in retrieved book content.
  - Three difficulty settings: `Easy` (directly stated facts), `Medium` (connecting 2 concepts), and `Hard` (deeper conceptual reasoning).
  - **Deterministic Output Validation**: verifies exactly 4 options (`A`, `B`, `C`, `D`), exactly one valid uppercase `correct_option`, and a non-empty explanation. Malformed items are automatically discarded.
  - **Token Jaccard Duplicate Detection**: filters out near-duplicate or rephrased questions without extra LLM overhead.
  - **Interactive 3-Stage Practice Flow**:
    1. *Quiz Setup*: topic entry, question count (5/10/15/20), difficulty selection, and generation progress bar.
    2. *Interactive Quiz*: progress badge (`Question X of N`), question text, 4 radio options, `Check Answer` button, instant visual feedback (green/red styling), grounded explanation, and `[View Source Page]` button.
    3. *Results & Review*: final score (e.g. `4/5`), accuracy percentage, performance assessment note, retry/restart actions, and question-by-question review breakdown.
- **Grounding Integrity & Memory Non-Contamination**:
  - All learning content is derived strictly from current-turn hybrid RAG retrieval (FAISS + SQLite FTS5 BM25 + RRF).
  - Phase 9 conversation memory assists with query continuity and follow-up understanding, but is strictly prohibited from serving as factual book evidence.
  - Phase 10 PDF Source References (`SourceReference`) link every summary, explanation, and quiz question directly to the authoritative PDF page via `PdfPageViewerDialog`.
- **GUI Integration**:
  - `Tools` menu actions: `Generate Summary...`, `Explain Topic / Concept...`, and `Practice MCQs / Quiz...`.
  - Chat interface toolbar buttons: `Summary`, `Explain`, and `Quiz / MCQs` for 1-click access directly from active conversations.

### Phase 12 — Performance & Memory Optimization 
- **Database Connection & Pragmas**: SQLite connection initialized with `PRAGMA synchronous = NORMAL;`, `PRAGMA cache_size = -8000;` (8MB in-memory page cache), and `PRAGMA temp_store = MEMORY;` ensuring zero disk sync stalls in WAL mode while preserving full ACID reliability.
- **Composite Table Indexes**: Added composite SQLite indexes `idx_book_pages_composite(book_id, page_number)` and `idx_book_chunks_composite(book_id, chunk_index)` to accelerate chunk hydration and page lookups.
- **Elimination of N+1 Vector Queries**: Replaced individual chunk queries in `VectorIndexManager.search_similar_chunks` with single batch `get_chunks_with_metadata` query, reducing roundtrips from 25–75 per search to 1.
- **FTS5 Query Optimization**: Virtual table full-text queries without book filtering query `book_chunks_fts.rowid` directly without joining `book_chunks`.
- **Bounded Pixmap Memory Cache**: `PdfPageViewerDialog` bounds pixmap cache to an LRU of 4 pages, reclaiming up to 150+ MB RAM during document navigation.
- **Filesystem Stat Caching**: `build_source_references` memoizes `Path.is_file()` across citations, eliminating redundant OS stat calls during RAG retrieval.
- **Dense Score Preservation**: Preserved true dense cosine similarity in `SearchResult.dense_score` throughout hybrid RRF ranking.

### Phase 13 — Application Stabilization & UI/UX Bug Resolution 
- **Ollama Thinking Token & Output Resolution**: Addressed `qwen3.5:4b` thinking-token mode by passing `think=False` and ensuring immediate token yield. Fixed `generate_chat` to execute direct `stream=False` requests.
- **Empty Assistant Message Prevention**: Validated assistant response content inside `ChatWorker` and `ChatWidget`—empty generations raise explicit actionable errors rather than saving empty messages.
- **Worker & Threading Stability**: Hardened `ChatWorker` lifecycle with non-blocking graceful cancellation, state isolation, and leak-free thread cleanup.
- **Document Workspace Layout Repair**: Connected and enabled workspace bottom composer input and ask button; automatically hides composer bar when switched to AI Chat view to reclaim vertical space.
- **Sidebar & Controls Repair**: Enabled sidebar "AI & Model Settings" button and ensured all controls and menu triggers work reliably.
- **Chat Message Auto-Resizing**: Fixed `ChatMessageWidget` dynamic height calculations to eliminate text clipping across window resize events.
- **Test Suite**: Added `tests/test_phase13.py` with 6 new tests; full regression suite passing with **200/200 tests**.

---

## Project Structure

```text
project_3/
├── app/
│   ├── __init__.py
│   ├── main.py                      # Application entry point
│   ├── ai/
│   │   ├── __init__.py              # Public AI package exports
│   │   ├── ai_errors.py             # AI error hierarchy
│   │   ├── learning_models.py       # Dataclasses: SummaryResult, ExplanationResult, MCQ, MCQSet
│   │   ├── learning_service.py      # Grounded AI learning features coordinator
│   │   ├── ollama_manager.py        # Ollama detection, server, and model manager (D:\OllamaModels)
│   │   ├── llm_client.py            # Local Ollama streaming chat client (with JSON mode format support)
│   │   └── prompt_builder.py        # Grounded system prompts, summary/explanation/MCQ prompt builders
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py                # AppConfig: paths, geometry, chunking, embeddings, vectorstore & AI
│   ├── database/
│   │   ├── __init__.py
│   │   ├── connection.py            # open_connection() factory (WAL, foreign keys)
│   │   ├── models.py                # BookRecord, BookPage, BookChunk, ChunkEmbedding dataclasses
│   │   ├── book_repository.py       # SQLite CRUD for books, pages, chunks, and embeddings
│   │   └── conversation_repository.py # SQLite CRUD for conversations and messages
│   ├── gui/
│   │   ├── __init__.py
│   │   ├── main_window.py           # MainWindow — library, viewer, extraction, indexing, chat, memory & learning tools
│   │   ├── pdf_viewer.py            # Viewer with PDF Reader, Extracted Text & Text Chunks tabs
│   │   ├── pdf_page_viewer.py       # Dedicated PDF Source Page Viewer dialog with zoom & page navigation
│   │   ├── chat_widget.py           # Full-featured PySide6 AI chat workspace with retrieval, memory & learning tools
│   │   ├── chat_message.py          # Message bubble with clickable citations, View Page & expandable excerpts
│   │   ├── summary_dialog.py        # Dedicated dialog for grounded book summaries and PDF source inspection
│   │   ├── explanation_dialog.py    # Dedicated dialog for multi-style educational concept explanations
│   │   ├── mcq_dialog.py            # Interactive 3-stage practice quiz & MCQ assessment dialog
│   │   ├── conversation_memory_dialog.py # Dialog for conversation memory, rolling summaries & entity inspection
│   │   ├── rag_diagnostics_dialog.py # Modal dialog for RAG query, memory trace & PDF source inspection
│   │   └── model_settings_dialog.py # Dialog for AI & RAG retrieval configuration
│   ├── memory/
│   │   ├── __init__.py              # Public exports for memory package
│   │   ├── models.py                # ConversationMemory, EntityRecord, SourceProvenanceRecord models
│   │   ├── context_manager.py       # ConversationContextManager (lifecycle, turn updates, rolling summaries)
│   │   ├── follow_up_resolver.py    # AdvancedFollowUpResolver (pronouns, multi-entity comparisons, step references)
│   │   └── token_manager.py         # MemoryTokenManager & MemoryBudgetConfig (pruning & budgeting)
│   ├── pdf/
│   │   ├── __init__.py
│   │   ├── validator.py             # PdfValidator (5-step validation pipeline)
│   │   ├── storage.py               # PdfStorage (copy, page count, delete)
│   │   ├── extractor.py             # PdfTextExtractor (page-by-page text cleanup)
│   │   ├── worker.py                # PdfExtractionWorker (QThread background worker)
│   │   ├── chunker.py               # TextChunker & ChunkConfig (page-aware chunking)
│   │   ├── chunking_worker.py       # ChunkingWorker (QThread background worker)
│   │   ├── embedding_manager.py     # LocalEmbeddingManager (local model download/load/inference)
│   │   └── embedding_worker.py      # EmbeddingWorker (QThread background worker)
│   ├── rag/
│   │   ├── __init__.py              # Public RAG package exports
│   │   ├── fts_indexer.py           # SQLite FTS5 indexer, query sanitization, and BM25 search
│   │   ├── hybrid_retriever.py      # HybridRetriever combining dense & lexical search with RRF
│   │   ├── query_understanding.py   # Intent classification, page range extraction & decomposition
│   │   ├── reranker.py              # Local Cross-Encoder reranker (ms-marco-MiniLM-L-6-v2 on CPU)
│   │   ├── chapter_detector.py      # PyMuPDF TOC outline and heading-based chapter detection
│   │   ├── retriever.py             # DocumentRetriever (embedding + filtered FAISS search)
│   │   ├── context_builder.py       # ContextBuilder with boundary neighbor expansion & budgeting
│   │   ├── citation_manager.py      # CitationManager & Citation dataclass
│   │   ├── source_reference.py      # SourceReference, RAGResponse, build_source_references & page index helpers
│   │   ├── source_validator.py      # Deterministic citation validation & grounding verification
│   │   └── rag_pipeline.py          # End-to-end RAG orchestrator with diagnostic tracing & structured response
│   ├── vectorstore/
│   │   ├── __init__.py              # Public exports for vectorstore package
│   │   ├── vector_errors.py         # VectorStoreError hierarchy
│   │   ├── vector_config.py         # VectorIndexConfig, IndexMetadata, SearchResult
│   │   ├── faiss_store.py           # FaissVectorStore (IndexIDMap2 wrapping IndexFlatIP)
│   │   ├── index_manager.py         # VectorIndexManager (SQLite integration, search, sync)
│   │   └── indexing_worker.py       # IndexingWorker (QThread background worker)
│   └── workers/
│       ├── __init__.py              # Public workers package exports
│       └── chat_worker.py           # Background QThread for non-blocking streaming RAG chat & memory updates
├── tests/
│   ├── __init__.py
│   ├── test_gui_foundation.py       # Phase 1 GUI regression tests
│   ├── test_phase2.py               # Phase 2 upload/storage/DB tests
│   ├── test_phase3.py               # Phase 3 extraction, worker & viewer tests
│   ├── test_phase4.py               # Phase 4 chunking, overlap, worker & SQLite tests
│   ├── test_phase5.py               # Phase 5 embedding model, BLOB storage, batching & worker tests
│   ├── test_phase6.py               # Phase 6 FAISS indexing, similarity search, sync & worker tests
│   ├── test_phase7.py               # Phase 7 Ollama detection, streaming, RAG, citations & chat tests
│   ├── test_phase8.py               # Phase 8 FTS5, hybrid RRF, query analysis, reranking, grounding tests
│   ├── test_phase9.py               # Phase 9 memory persistence, follow-up resolution, token budgeting & GUI tests
│   ├── test_phase10.py              # Phase 10 source references, page index conversion, PDF viewer & GUI tests
│   ├── test_phase11.py              # Phase 11 summaries, explanations, MCQs, duplicate detection & learning dialog tests
│   ├── test_phase12.py              # Phase 12 performance pragmas, composite indexes, batch queries, bounded cache tests
│   └── test_phase13.py              # Phase 13 Ollama streaming/thinking, empty response guard, worker lifecycle & layout tests
├── data/
│   ├── .gitkeep
│   ├── books/                       # Imported PDFs (created at runtime)
│   ├── models/                      # Locally cached embedding models (created at runtime)
│   ├── vectorstore/                 # Persistent FAISS vector indexes (created at runtime)
│   └── library.db                   # SQLite metadata, pages, chunks, embeddings & conversations
├── Documentation.txt
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `PySide6` | ≥ 6.6.0 | Native desktop GUI framework |
| `PyMuPDF` | 1.23.8 | PDF validation, page-count reading, text extraction, and page rendering |
| `torch` | ≥ 2.1.0 | PyTorch tensor operations and CPU/GPU neural network execution |
| `transformers` | ≥ 4.35.0 | HuggingFace tokenizer and transformer model loader for sentence embeddings |
| `faiss-cpu` | ≥ 1.7.4 | Local vector indexing and fast inner product / cosine similarity search |

---

## Installation & Running

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.main
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```


<img width="1502" height="982" alt="image" src="https://github.com/user-attachments/assets/d24927a5-869d-46d6-af81-e7ee21e51a77" />

