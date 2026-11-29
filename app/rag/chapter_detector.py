"""Chapter detection and outline parsing using PyMuPDF and heading heuristics."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ChapterInfo:
    """Detected chapter outline metadata."""

    chapter_number: int
    title: str
    start_page: int
    end_page: int


_CHAPTER_REGEX = re.compile(
    r"(?m)^(?:CHAPTER|Chapter)\s+(\d+|[IVXLCDM]+)[\s:.-]*([^\n]*)",
    re.IGNORECASE,
)

_ROMAN_NUMERALS: dict[str, int] = {
    "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10,
    "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15, "xvi": 16, "xvii": 17, "xviii": 18, "xix": 19, "xx": 20,
}


def _parse_num(val: str) -> int | None:
    val_clean = val.strip().lower()
    if val_clean.isdigit():
        return int(val_clean)
    if val_clean in _ROMAN_NUMERALS:
        return _ROMAN_NUMERALS[val_clean]
    return None


class ChapterDetector:
    """Detects chapters from PDF table of contents (TOC) with page text fallback."""

    def detect_chapters(self, pdf_path: Path) -> list[ChapterInfo]:
        """Extract chapter list with start and end pages from a PDF file."""
        if not pdf_path.exists():
            return []

        try:
            import fitz  # PyMuPDF
            doc = fitz.open(str(pdf_path))
            total_pages = doc.page_count
            toc = doc.get_toc()  # list of [level, title, page_number]
        except Exception as exc:
            logger.warning("Failed opening PDF %s for chapter detection: %s", pdf_path, exc)
            return []

        chapters: list[ChapterInfo] = []

        # 1. First attempt: parse native PDF Table of Contents
        if toc:
            toc_chapters: list[tuple[int, str, int]] = []
            for item in toc:
                level, title, page = item[0], item[1].strip(), item[2]
                m = re.search(r"\bchapter\s+(\d+|[ivxlcdm]+)\b", title, re.IGNORECASE)
                if m:
                    num = _parse_num(m.group(1))
                    if num is not None:
                        toc_chapters.append((num, title, max(1, page)))
                elif level == 1 and not toc_chapters:
                    # Generic level 1 heading
                    toc_chapters.append((len(toc_chapters) + 1, title, max(1, page)))

            if toc_chapters:
                for idx, (num, title, start_p) in enumerate(toc_chapters):
                    if idx + 1 < len(toc_chapters):
                        end_p = max(start_p, toc_chapters[idx + 1][2] - 1)
                    else:
                        end_p = total_pages
                    chapters.append(
                        ChapterInfo(
                            chapter_number=num,
                            title=title,
                            start_page=start_p,
                            end_page=end_p,
                        )
                    )
                doc.close()
                return chapters

        # 2. Fallback attempt: scan page texts for "Chapter X" heading markers
        detected_pages: list[tuple[int, str, int]] = []
        try:
            for p_idx in range(min(total_pages, 500)):  # scan up to first 500 pages
                page_text = doc[p_idx].get_text("text")
                m = _CHAPTER_REGEX.search(page_text)
                if m:
                    num = _parse_num(m.group(1))
                    if num is not None and not any(dp[0] == num for dp in detected_pages):
                        raw_title = m.group(2).strip() or f"Chapter {num}"
                        detected_pages.append((num, raw_title, p_idx + 1))
        except Exception as exc:
            logger.warning("Error scanning text for chapters: %s", exc)

        doc.close()

        for idx, (num, title, start_p) in enumerate(detected_pages):
            if idx + 1 < len(detected_pages):
                end_p = max(start_p, detected_pages[idx + 1][2] - 1)
            else:
                end_p = total_pages
            chapters.append(
                ChapterInfo(
                    chapter_number=num,
                    title=title,
                    start_page=start_p,
                    end_page=end_p,
                )
            )

        return chapters

    def find_chapter(self, pdf_path: Path, chapter_number: int) -> ChapterInfo | None:
        """Find a specific chapter by its integer number."""
        chapters = self.detect_chapters(pdf_path)
        for c in chapters:
            if c.chapter_number == chapter_number:
                return c
        return None
