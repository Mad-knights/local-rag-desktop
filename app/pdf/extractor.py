"""Page-by-page PDF text extraction with whitespace cleanup and progress hooks."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


class PdfExtractionError(RuntimeError):
    """Raised when a PDF cannot be opened or extracted."""


class PdfExtractionCancelled(RuntimeError):
    """Raised internally when extraction is cancelled before completion."""


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Cleaned text extracted from a single PDF page."""

    page_number: int  # 1-based page number
    text_content: str
    char_count: int


_INLINE_WS_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class PdfTextExtractor:
    """Extracts and cleans text page-by-page from text-based PDF documents."""

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """Normalize whitespace while preserving paragraph boundaries."""
        if not raw_text:
            return ""

        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        cleaned_lines = [
            _INLINE_WS_RE.sub(" ", line).strip()
            for line in normalized.split("\n")
        ]
        joined = "\n".join(cleaned_lines)
        collapsed = _MULTI_NEWLINE_RE.sub("\n\n", joined)
        return collapsed.strip()

    @staticmethod
    def extract_pages(
        pdf_path: Path,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[ExtractedPage]:
        """Extract cleaned text from every page of *pdf_path*.

        Preserves 1-based page numbers, handles empty pages gracefully,
        and invokes *progress_callback(current_page, total_pages)* after
        each page.
        """
        if not pdf_path.exists():
            raise PdfExtractionError(f"PDF file not found: '{pdf_path}'")

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            raise PdfExtractionError(
                f"Failed to open PDF '{pdf_path.name}': {exc}"
            ) from exc

        pages: list[ExtractedPage] = []
        try:
            total_pages = doc.page_count
            for index in range(total_pages):
                if cancel_check is not None and cancel_check():
                    raise PdfExtractionCancelled("PDF extraction cancelled.")

                page_number = index + 1
                try:
                    raw = doc.load_page(index).get_text("text") or ""
                except Exception:
                    raw = ""

                cleaned = PdfTextExtractor.clean_text(raw)
                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text_content=cleaned,
                        char_count=len(cleaned),
                    )
                )

                if progress_callback is not None:
                    progress_callback(page_number, total_pages)
        finally:
            doc.close()

        return pages
