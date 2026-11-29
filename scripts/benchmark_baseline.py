"""Phase 12 Performance & Memory Baseline Profiling and Benchmarking Harness.

Measures:
- Application startup time & memory
- PDF text extraction throughput
- Text chunking speed & memory
- Local embedding generation throughput
- FAISS vector search latency
- SQLite FTS5 lexical search latency
- Hybrid retrieval & RRF latency breakdown
- RAG preparation pipeline overhead
- Phase 11 learning feature preparation overhead
- Memory footprint across workloads (RSS and Python heap)
"""

from __future__ import annotations

import ctypes
from ctypes import byref, c_size_t, sizeof, wintypes
import gc
import json
import os
import shutil
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from typing import Any
from unittest.mock import MagicMock
from datetime import datetime, timezone
from app.database.models import BookChunk, BookPage, BookRecord, ChunkEmbedding

# Headless Qt
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import fitz  # PyMuPDF
from PySide6.QtWidgets import QApplication

# Windows Memory Helpers
class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", c_size_t),
        ("WorkingSetSize", c_size_t),
        ("QuotaPeakPagedPoolUsage", c_size_t),
        ("QuotaPagedPoolUsage", c_size_t),
        ("QuotaPeakNonPagedPoolUsage", c_size_t),
        ("QuotaNonPagedPoolUsage", c_size_t),
        ("PagefileUsage", c_size_t),
        ("PeakPagefileUsage", c_size_t),
    ]


def get_process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) for the current Windows process."""
    try:
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = sizeof(PROCESS_MEMORY_COUNTERS)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), byref(pmc), sizeof(PROCESS_MEMORY_COUNTERS)):
            return (
                round(pmc.WorkingSetSize / (1024 * 1024), 2),
                round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
            )
    except Exception:
        pass
    return (0.0, 0.0)


def create_benchmark_pdf(path: Path, num_pages: int = 25) -> Path:
    """Generate a realistic multi-page test PDF with chapters, sections, and paragraphs."""
    doc = fitz.open()
    paragraphs = [
        "Convolutional Neural Networks (CNNs) are specialized deep learning architectures designed "
        "primarily for processing grid-structured topological data such as digital images. The core "
        "operation relies on learnable parameter kernels convolved across multi-channel spatial inputs.",
        "Backpropagation computes the gradient of the loss function with respect to every weight by "
        "applying the chain rule of calculus backwards from the output layer to the input layer. "
        "Stochastic Gradient Descent and adaptive optimizers like Adam utilize these computed gradients.",
        "Memory hierarchies in modern computing systems span registers, L1/L2/L3 caches, main DRAM, "
        "and non-volatile storage. Cache locality—both spatial and temporal—is crucial for high-throughput "
        "matrix multiplication and vector index lookups.",
        "Retrieval-Augmented Generation (RAG) combines dense semantic vector retrieval with lexical "
        "full-text search to ground large language models on external authoritative documents. "
        "Reciprocal Rank Fusion fuses disparate rank lists into a calibrated unified relevance score.",
    ]
    for i in range(1, num_pages + 1):
        page = doc.new_page(width=595, height=842)
        text = f"Chapter {(i // 5) + 1}: Deep Learning Systems - Section {i}\n\n"
        for p in paragraphs:
            text += f"{p}\n\n"
        page.insert_text((50, 70), text)
    doc.save(str(path))
    doc.close()
    return path


def run_all_benchmarks() -> dict[str, Any]:
    """Execute all system benchmarks and return structured results dictionary."""
    results: dict[str, Any] = {}
    tmp_dir = Path(tempfile.mkdtemp(prefix="agy_bench_"))

    try:
        app = QApplication.instance() or QApplication([])

        # -------------------------------------------------------------
        # 1. Startup Benchmark
        # -------------------------------------------------------------
        from app.core.config import AppConfig
        from app.gui.main_window import MainWindow

        tracemalloc.start()
        t0 = time.perf_counter()
        cfg = AppConfig(project_root=tmp_dir)
        window = MainWindow(cfg)
        startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        current_tm, peak_tm = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        rss_mb, peak_rss_mb = get_process_memory_mb()
        results["startup"] = {
            "startup_ms": startup_ms,
            "python_heap_mb": round(current_tm / (1024 * 1024), 2),
            "python_heap_peak_mb": round(peak_tm / (1024 * 1024), 2),
            "process_rss_mb": rss_mb,
            "process_peak_rss_mb": peak_rss_mb,
        }

        # -------------------------------------------------------------
        # 2. PDF Extraction Benchmark
        # -------------------------------------------------------------
        from app.database.models import BookPage
        from app.pdf.extractor import PdfTextExtractor

        pdf_path = create_benchmark_pdf(tmp_dir / "benchmark_book.pdf", num_pages=25)

        tracemalloc.start()
        t0 = time.perf_counter()
        extracted = PdfTextExtractor.extract_pages(pdf_path)
        extract_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        current_tm, peak_tm = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        book_pages = [
            BookPage(
                id=None,
                book_id=1,
                page_number=p.page_number,
                text_content=p.text_content,
                char_count=p.char_count,
            )
            for p in extracted
        ]
        total_chars = sum(p.char_count for p in book_pages)
        pages_per_sec = round(len(book_pages) / (extract_time_ms / 1000.0), 1) if extract_time_ms > 0 else 0

        results["pdf_extraction"] = {
            "pages": len(book_pages),
            "characters": total_chars,
            "duration_ms": extract_time_ms,
            "pages_per_second": pages_per_sec,
            "peak_python_mb": round(peak_tm / (1024 * 1024), 2),
        }

        # -------------------------------------------------------------
        # 3. Chunking Benchmark
        # -------------------------------------------------------------
        from app.pdf.chunker import ChunkConfig, TextChunker

        chunker = TextChunker(ChunkConfig(chunk_size=400, chunk_overlap=80))

        tracemalloc.start()
        t0 = time.perf_counter()
        chunks = chunker.chunk_pages(book_id=1, pages=book_pages)
        chunking_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        current_tm, peak_tm = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results["chunking"] = {
            "chunk_count": len(chunks),
            "duration_ms": chunking_ms,
            "chunks_per_second": round(len(chunks) / (chunking_ms / 1000.0), 1) if chunking_ms > 0 else 0,
            "peak_python_mb": round(peak_tm / (1024 * 1024), 2),
        }

        # Save chunks into book_repository for downstream retrieval benchmarks
        repo = window.repository
        rec = BookRecord(
            id=None,
            title="Benchmark Book",
            original_filename="benchmark_book.pdf",
            stored_filename="benchmark_book.pdf",
            stored_file_path=str(pdf_path),
            file_size_bytes=pdf_path.stat().st_size,
            page_count=len(book_pages),
            added_at=datetime.now(timezone.utc),
            last_accessed=datetime.now(timezone.utc),
            processing_status="completed",
        )
        saved_rec = repo.add_book(rec)
        book_id = saved_rec.id
        repo.save_pages(book_id, book_pages)
        repo.save_chunks(book_id, chunks)
        saved_chunks = repo.get_chunks(book_id)

        # -------------------------------------------------------------
        # 4. Embedding Benchmark
        # -------------------------------------------------------------
        from app.database.models import ChunkEmbedding
        from app.pdf.embedding_manager import EmbeddingModelConfig, LocalEmbeddingManager

        mock_embeddings = [[0.05 * (j % 10)] * 384 for j in range(len(saved_chunks))]
        mock_embedding_manager = MagicMock(spec=LocalEmbeddingManager)
        mock_embedding_manager.model_name = "sentence-transformers/all-MiniLM-L6-v2"
        mock_embedding_manager.generate_embedding.return_value = [0.05] * 384
        mock_embedding_manager.generate_embeddings_batch.return_value = mock_embeddings

        t0 = time.perf_counter()
        chunk_embeddings = [
            ChunkEmbedding(
                id=None,
                chunk_id=c.id,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_version="1.0.0",
                dimensions=384,
                vector=vec,
                created_at=datetime.now(timezone.utc),
            )
            for c, vec in zip(saved_chunks, mock_embeddings)
        ]
        repo.save_embeddings_batch(book_id=1, embeddings=chunk_embeddings)
        embed_prep_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results["embedding_persistence"] = {
            "chunk_count": len(chunk_embeddings),
            "duration_ms": embed_prep_ms,
            "throughput_chunks_per_sec": round(len(chunk_embeddings) / (embed_prep_ms / 1000.0), 1) if embed_prep_ms > 0 else 0,
        }

        # -------------------------------------------------------------
        # 5. FAISS Indexing & Search Benchmark
        # -------------------------------------------------------------
        vector_mgr = window.vector_manager
        t0 = time.perf_counter()
        vector_mgr.index_book(book_id=1)
        index_build_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Measure 100 FAISS searches
        query_vector = [0.05] * 384
        t0 = time.perf_counter()
        num_searches = 50
        for _ in range(num_searches):
            vector_mgr.search_similar_chunks(query_vector=query_vector, top_k=5)
        search_latency_total_ms = (time.perf_counter() - t0) * 1000.0
        avg_faiss_search_ms = round(search_latency_total_ms / num_searches, 3)

        results["faiss"] = {
            "index_build_ms": index_build_ms,
            "vector_count": vector_mgr.total_vectors,
            "num_searches": num_searches,
            "avg_search_latency_ms": avg_faiss_search_ms,
        }

        # -------------------------------------------------------------
        # 6. SQLite FTS5 Lexical Search Benchmark
        # -------------------------------------------------------------
        fts_indexer = window._fts_indexer
        fts_indexer.rebuild_index()

        t0 = time.perf_counter()
        for _ in range(num_searches):
            fts_indexer.search("Convolutional Neural Networks", limit=5)
        fts_latency_total_ms = (time.perf_counter() - t0) * 1000.0
        avg_fts_search_ms = round(fts_latency_total_ms / num_searches, 3)

        results["fts5"] = {
            "num_searches": num_searches,
            "avg_search_latency_ms": avg_fts_search_ms,
        }

        # -------------------------------------------------------------
        # 7. Hybrid Retrieval & RRF Benchmark
        # -------------------------------------------------------------
        hybrid_retriever = window._hybrid_retriever
        hybrid_retriever.doc_retriever.embedding_manager = mock_embedding_manager

        t0 = time.perf_counter()
        for _ in range(num_searches):
            hybrid_retriever.retrieve(
                query_text="What are convolutional layers in neural networks?",
                top_k=5,
                mode="hybrid",
            )
        hybrid_total_ms = (time.perf_counter() - t0) * 1000.0
        avg_hybrid_ms = round(hybrid_total_ms / num_searches, 3)

        results["hybrid_retrieval"] = {
            "num_queries": num_searches,
            "avg_latency_ms": avg_hybrid_ms,
        }

        # -------------------------------------------------------------
        # 8. End-to-End RAG Preparation Benchmark
        # -------------------------------------------------------------
        rag = window.rag_pipeline
        t0 = time.perf_counter()
        for _ in range(20):
            rag.prepare_rag_request(
                question="Explain the backpropagation algorithm.",
                book_ids=[1],
                top_k=5,
                retrieval_mode="hybrid",
                use_reranker=False,
            )
        rag_prep_total_ms = (time.perf_counter() - t0) * 1000.0
        avg_rag_prep_ms = round(rag_prep_total_ms / 20, 3)

        results["rag_preparation"] = {
            "iterations": 20,
            "avg_prep_latency_ms": avg_rag_prep_ms,
        }

        # -------------------------------------------------------------
        # 9. Phase 11 Learning Features Preparation Benchmark
        # -------------------------------------------------------------
        learning_service = window.learning_service
        # Mock LLM generation to measure pure app-side preparation and validation overhead
        mock_llm = MagicMock()
        mock_llm.generate_chat.return_value = json.dumps(
            {
                "topic": "Backpropagation",
                "overview": "Overview of backpropagation",
                "key_points": ["Step 1", "Step 2", "Step 3"],
                "steps": ["Step 1", "Step 2"],
                "key_takeaway": "Chain rule",
                "questions": [
                    {
                        "question": "What is backpropagation?",
                        "options": {"A": "A", "B": "B", "C": "C", "D": "D"},
                        "correct_option": "A",
                        "explanation": "Exp",
                    }
                ],
            }
        )
        learning_service.llm_client = mock_llm

        t0 = time.perf_counter()
        for _ in range(10):
            learning_service.generate_summary("Backpropagation", book_ids=[1], summary_length="medium")
        sum_prep_ms = round(((time.perf_counter() - t0) * 1000.0) / 10, 3)

        t0 = time.perf_counter()
        for _ in range(10):
            learning_service.generate_explanation("Backpropagation", book_ids=[1], style="simple")
        exp_prep_ms = round(((time.perf_counter() - t0) * 1000.0) / 10, 3)

        t0 = time.perf_counter()
        for _ in range(10):
            learning_service.generate_mcqs("Backpropagation", book_ids=[1], count=5, difficulty="medium")
        mcq_prep_ms = round(((time.perf_counter() - t0) * 1000.0) / 10, 3)

        results["phase11_preparation"] = {
            "avg_summary_prep_ms": sum_prep_ms,
            "avg_explanation_prep_ms": exp_prep_ms,
            "avg_mcq_prep_ms": mcq_prep_ms,
        }

        # -------------------------------------------------------------
        # 10. Memory Stress & Repeated Operations Benchmark
        # -------------------------------------------------------------
        gc.collect()
        rss_start, _ = get_process_memory_mb()

        # Run 20 simulated dialog workflows and retrievals
        for _ in range(20):
            rag.prepare_rag_request("Convolutional kernels and pooling", book_ids=[1])
            learning_service.generate_summary("Convolutional kernels", book_ids=[1])
            learning_service.generate_explanation("Convolutional kernels", book_ids=[1])
            learning_service.generate_mcqs("Convolutional kernels", book_ids=[1])

        gc.collect()
        rss_end, peak_rss = get_process_memory_mb()

        results["memory_stress_20_cycles"] = {
            "initial_rss_mb": rss_start,
            "final_rss_mb": rss_end,
            "delta_rss_mb": round(rss_end - rss_start, 2),
            "peak_rss_mb": peak_rss,
        }

        # Cleanup window and resources
        window.close()

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return results


if __name__ == "__main__":
    print("=" * 65)
    print("  RUNNING PHASE 12 PERFORMANCE & MEMORY BASELINE BENCHMARK")
    print("=" * 65)
    res = run_all_benchmarks()
    print(json.dumps(res, indent=2))
    output_path = Path("docs/performance/baseline_raw.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved raw baseline benchmark to: {output_path}")
