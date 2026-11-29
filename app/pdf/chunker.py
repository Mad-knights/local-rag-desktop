"""Page-aware text chunking with configurable token budget, overlap, and structure preservation."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from app.database.models import BookChunk, BookPage

# Sentence-boundary splitting regex: splits on punctuation followed by whitespace/newline
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)


def estimate_tokens(text: str) -> int:
    """Estimate token count for a text segment.

    Uses a robust whitespace/punctuation-aware word tokenizer with a standard
    1.3 token-per-word multiplier (matching standard subword tokenizers like
    cl100k_base or LLaMA/Mistral BPE for English text). Ensures 0 for empty strings.
    """
    if not text or not text.strip():
        return 0
    words = text.strip().split()
    # Approx 1.3 tokens per whitespace-delimited word
    return max(1, int(len(words) * 1.3))


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    """Configuration parameters for the text chunking algorithm."""

    chunk_size: int = 800         # target max tokens per chunk
    chunk_overlap: int = 150      # target token overlap between consecutive chunks

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap cannot be negative, got {self.chunk_overlap}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than chunk_size ({self.chunk_size})"
            )


@dataclass(slots=True)
class _TextSegment:
    """A granular unit of text (paragraph or sentence) tied to a specific PDF page."""

    text: str
    page_number: int
    token_count: int


class TextChunker:
    """Divides page-extracted text into overlapping, page-aware chunks.

    Design principles:
    1. Page-aware: tracks start_page and end_page accurately.
    2. Document structure preservation: attempts to keep paragraphs together;
       if a paragraph exceeds chunk_size, breaks by sentences; if a sentence
       exceeds chunk_size, breaks by words.
    3. Overlap consistency: carries forward trailing segments from the previous
       chunk matching the desired chunk_overlap budget.
    4. Clean output: no empty chunks, meaningful whitespace preserved.
    """

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self._config = config or ChunkConfig()

    @property
    def config(self) -> ChunkConfig:
        return self._config

    def chunk_pages(
        self,
        book_id: int,
        pages: Sequence[BookPage],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[BookChunk]:
        """Divide *pages* into an ordered list of :class:`BookChunk` objects.

        *pages* should be sorted by `page_number`.
        """
        if not pages:
            return []

        # 1. Break pages into granular segments (paragraphs / split sentences)
        segments: list[_TextSegment] = []
        total_pages = len(pages)

        for idx, page in enumerate(pages):
            cleaned = page.text_content.strip() if page.text_content else ""
            if cleaned:
                page_segments = self._break_into_segments(cleaned, page.page_number)
                segments.extend(page_segments)

            if progress_callback is not None:
                progress_callback(idx + 1, total_pages)

        if not segments:
            return []

        # 2. Assemble segments into chunks using target size & overlap
        chunks: list[BookChunk] = []
        chunk_size = self._config.chunk_size
        chunk_overlap = self._config.chunk_overlap

        current_segments: list[_TextSegment] = []
        current_tokens = 0
        chunk_index = 0
        now = _now_utc()

        i = 0
        while i < len(segments):
            seg = segments[i]

            # If adding this segment fits within budget (or we haven't added anything yet)
            if not current_segments or (current_tokens + seg.token_count <= chunk_size):
                current_segments.append(seg)
                current_tokens += seg.token_count
                i += 1
            else:
                # Emit current chunk
                chunk = self._emit_chunk(book_id, chunk_index, current_segments, now)
                chunks.append(chunk)
                chunk_index += 1

                # Calculate overlap: take segments from the end of current_segments
                # such that their cumulative tokens roughly equal chunk_overlap
                overlap_segments: list[_TextSegment] = []
                overlap_tokens = 0
                for s in reversed(current_segments):
                    if overlap_tokens + s.token_count <= chunk_overlap:
                        overlap_segments.insert(0, s)
                        overlap_tokens += s.token_count
                    else:
                        break

                current_segments = overlap_segments
                current_tokens = overlap_tokens
                # Note: loop continues with segment[i] now added to the overlap

        # Emit remaining segments if any
        if current_segments:
            chunk = self._emit_chunk(book_id, chunk_index, current_segments, now)
            chunks.append(chunk)

        return chunks

    def _break_into_segments(self, text: str, page_number: int) -> list[_TextSegment]:
        """Split page text by paragraphs, decomposing large paragraphs into sentences/words."""
        segments: list[_TextSegment] = []
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        for p in paragraphs:
            p_tokens = estimate_tokens(p)
            if p_tokens <= self._config.chunk_size:
                segments.append(_TextSegment(text=p, page_number=page_number, token_count=p_tokens))
            else:
                # Paragraph is too long: break into sentences
                sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(p) if s.strip()]
                for s in sentences:
                    s_tokens = estimate_tokens(s)
                    if s_tokens <= self._config.chunk_size:
                        segments.append(_TextSegment(text=s, page_number=page_number, token_count=s_tokens))
                    else:
                        # Sentence is unusually long: break by words
                        words = s.split()
                        sub_words: list[str] = []
                        # Word limit based on target tokens / 1.3
                        max_words_per_slice = max(1, int(self._config.chunk_size / 1.3))
                        for w in words:
                            sub_words.append(w)
                            if len(sub_words) >= max_words_per_slice:
                                slice_text = " ".join(sub_words)
                                segments.append(
                                    _TextSegment(
                                        text=slice_text,
                                        page_number=page_number,
                                        token_count=estimate_tokens(slice_text),
                                    )
                                )
                                sub_words = []
                        if sub_words:
                            slice_text = " ".join(sub_words)
                            segments.append(
                                _TextSegment(
                                    text=slice_text,
                                    page_number=page_number,
                                    token_count=estimate_tokens(slice_text),
                                )
                            )

        return segments

    def _emit_chunk(
        self,
        book_id: int,
        chunk_index: int,
        segments: list[_TextSegment],
        created_at: datetime,
    ) -> BookChunk:
        """Create a BookChunk from a list of segments."""
        start_page = segments[0].page_number
        end_page = segments[-1].page_number
        combined_text = "\n\n".join(s.text for s in segments)
        total_tokens = sum(s.token_count for s in segments)

        return BookChunk(
            id=None,
            book_id=book_id,
            start_page=start_page,
            end_page=end_page,
            chunk_index=chunk_index,
            chunk_text=combined_text,
            token_count=total_tokens,
            created_at=created_at,
        )
