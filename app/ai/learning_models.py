"""Structured data models for AI Learning Features: Summaries, Explanations, and MCQs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from app.rag.source_reference import SourceReference


class SummaryResult:
    """Outcome of an AI-generated, document-grounded summary."""

    def __init__(
        self,
        title: str = "",
        topic: str = "",
        summary_type: str = "topic",
        length: str = "medium",
        overview: str = "",
        key_points: list[str] | None = None,
        bullet_points: list[str] | None = None,
        sources: list[SourceReference] | None = None,
        grounded: bool = True,
        is_grounded: bool | None = None,
        raw_response: str = "",
        raw_text: str = "",
    ) -> None:
        self.title = title or topic or ""
        self.summary_type = summary_type
        self.length = length
        self.overview = overview
        self.key_points = key_points if key_points is not None else (bullet_points if bullet_points is not None else [])
        self.sources = sources or []
        self.grounded = grounded if is_grounded is None else is_grounded
        self.raw_response = raw_response or raw_text or ""

    @property
    def topic(self) -> str:
        return self.title

    @topic.setter
    def topic(self, val: str) -> None:
        self.title = val

    @property
    def bullet_points(self) -> list[str]:
        return self.key_points

    @bullet_points.setter
    def bullet_points(self, val: list[str]) -> None:
        self.key_points = val

    @property
    def is_grounded(self) -> bool:
        return self.grounded

    @is_grounded.setter
    def is_grounded(self, val: bool) -> None:
        self.grounded = val

    @property
    def raw_text(self) -> str:
        if self.key_points:
            return "\n".join(f"- {p}" for p in self.key_points)
        return self.raw_response

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "topic": self.title,
            "summary_type": self.summary_type,
            "length": self.length,
            "overview": self.overview,
            "key_points": list(self.key_points),
            "bullet_points": list(self.key_points),
            "grounded": self.grounded,
            "is_grounded": self.grounded,
            "raw_response": self.raw_response,
            "raw_text": self.raw_text,
            "sources": [s.to_dict() for s in self.sources],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SummaryResult:
        srcs = [SourceReference.from_dict(s) for s in data.get("sources", [])]
        pts = data.get("key_points") or data.get("bullet_points") or []
        t = data.get("title") or data.get("topic") or ""
        return cls(
            title=str(t),
            summary_type=str(data.get("summary_type", "topic")),
            length=str(data.get("length", "medium")),
            overview=str(data.get("overview", "")),
            key_points=list(pts),
            sources=srcs,
            grounded=bool(data.get("grounded", data.get("is_grounded", True))),
            raw_response=str(data.get("raw_response", data.get("raw_text", ""))),
        )


class ExplanationResult:
    """Outcome of an educational AI-generated topic explanation."""

    def __init__(
        self,
        title: str = "",
        topic: str = "",
        style: str = "simple",
        overview: str = "",
        steps: list[str] | None = None,
        key_takeaway: str = "",
        sources: list[SourceReference] | None = None,
        grounded: bool = True,
        is_grounded: bool | None = None,
        raw_response: str = "",
        raw_text: str = "",
    ) -> None:
        self.title = title or topic or ""
        self.style = style
        self.overview = overview
        self.steps = steps or []
        self.key_takeaway = key_takeaway
        self.sources = sources or []
        self.grounded = grounded if is_grounded is None else is_grounded
        self.raw_response = raw_response or raw_text or ""

    @property
    def topic(self) -> str:
        return self.title

    @topic.setter
    def topic(self, val: str) -> None:
        self.title = val

    @property
    def is_grounded(self) -> bool:
        return self.grounded

    @is_grounded.setter
    def is_grounded(self, val: bool) -> None:
        self.grounded = val

    @property
    def raw_text(self) -> str:
        return self.raw_response

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "topic": self.title,
            "style": self.style,
            "overview": self.overview,
            "steps": list(self.steps),
            "key_takeaway": self.key_takeaway,
            "grounded": self.grounded,
            "is_grounded": self.grounded,
            "raw_response": self.raw_response,
            "raw_text": self.raw_text,
            "sources": [s.to_dict() for s in self.sources],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExplanationResult:
        srcs = [SourceReference.from_dict(s) for s in data.get("sources", [])]
        t = data.get("title") or data.get("topic") or ""
        return cls(
            title=str(t),
            style=str(data.get("style", "simple")),
            overview=str(data.get("overview", "")),
            steps=list(data.get("steps", [])),
            key_takeaway=str(data.get("key_takeaway", "")),
            sources=srcs,
            grounded=bool(data.get("grounded", data.get("is_grounded", True))),
            raw_response=str(data.get("raw_response", data.get("raw_text", ""))),
        )


@dataclass
class MCQ:
    """A single multiple choice question grounded in retrieved book excerpts."""

    question: str
    options: dict[str, str]            # Exactly {"A": "...", "B": "...", "C": "...", "D": "..."}
    correct_option: str                # "A", "B", "C", or "D"
    explanation: str
    difficulty: str = "medium"         # easy, medium, hard
    sources: list[SourceReference] = field(default_factory=list)
    user_answer: str | None = None
    is_correct: bool = False
    id: int | None = None
    source_reference: SourceReference | None = None

    def __post_init__(self) -> None:
        if self.source_reference is None and self.sources:
            self.source_reference = self.sources[0]
        elif self.source_reference is not None and not self.sources:
            self.sources = [self.source_reference]

    @property
    def user_selected_option(self) -> str | None:
        return self.user_answer

    @user_selected_option.setter
    def user_selected_option(self, val: str | None) -> None:
        self.user_answer = val

    def check_answer(self, option: str) -> bool:
        """Submit user answer and verify correctness."""
        self.user_answer = option.strip().upper()
        self.is_correct = (self.user_answer == self.correct_option.strip().upper())
        return self.is_correct

    def answer(self, option: str) -> bool:
        """Alias for check_answer."""
        return self.check_answer(option)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["user_selected_option"] = self.user_answer
        d["sources"] = [s.to_dict() for s in self.sources]
        if self.source_reference:
            d["source_reference"] = self.source_reference.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MCQ:
        srcs = [SourceReference.from_dict(s) for s in data.get("sources", [])]
        single_src = SourceReference.from_dict(data["source_reference"]) if data.get("source_reference") else (srcs[0] if srcs else None)
        u_ans = data.get("user_answer") or data.get("user_selected_option")
        return cls(
            question=str(data.get("question", "")),
            options=dict(data.get("options", {})),
            correct_option=str(data.get("correct_option", "")).upper(),
            explanation=str(data.get("explanation", "")),
            difficulty=str(data.get("difficulty", "medium")),
            sources=srcs,
            user_answer=u_ans,
            is_correct=bool(data.get("is_correct", False)),
            id=data.get("id"),
            source_reference=single_src,
        )


@dataclass
class MCQSet:
    """A collection of validated multiple choice questions for study and assessment."""

    topic: str
    difficulty: str = "medium"
    requested_count: int = 5
    questions: list[MCQ] = field(default_factory=list)
    sources: list[SourceReference] = field(default_factory=list)
    rejected_count: int = 0
    duplicate_count: int = 0
    _score: int = 0
    total_answered: int = 0

    @property
    def score(self) -> int:
        calc = sum(1 for q in self.questions if q.is_correct)
        return calc if calc > 0 or not self.questions else self._score

    @score.setter
    def score(self, val: int) -> None:
        self._score = val

    @property
    def question_count(self) -> int:
        return len(self.questions)

    @property
    def total_questions(self) -> int:
        return len(self.questions)

    @property
    def accuracy_percentage(self) -> float:
        answered = [q for q in self.questions if q.user_selected_option is not None]
        if not answered:
            return 0.0
        correct = sum(1 for q in answered if q.is_correct)
        return (correct / len(answered)) * 100.0

    @property
    def accuracy_percent(self) -> float:
        return self.accuracy_percentage

    @property
    def calculated_score(self) -> int:
        return sum(1 for q in self.questions if q.is_correct)

    def __post_init__(self) -> None:
        if self.score == 0:
            self.score = sum(1 for q in self.questions if q.is_correct)
        if self.total_answered == 0:
            self.total_answered = sum(1 for q in self.questions if q.user_selected_option is not None)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["questions"] = [q.to_dict() for q in self.questions]
        d["sources"] = [s.to_dict() for s in self.sources]
        d["score"] = self.calculated_score
        d["accuracy_percent"] = self.accuracy_percent
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MCQSet:
        qs = [MCQ.from_dict(q) for q in data.get("questions", [])]
        srcs = [SourceReference.from_dict(s) for s in data.get("sources", [])]
        return cls(
            topic=str(data.get("topic", "")),
            difficulty=str(data.get("difficulty", "medium")),
            requested_count=int(data.get("requested_count", len(qs))),
            questions=qs,
            sources=srcs,
            rejected_count=int(data.get("rejected_count", 0)),
            duplicate_count=int(data.get("duplicate_count", 0)),
            score=int(data.get("score", sum(1 for q in qs if q.is_correct))),
            total_answered=int(data.get("total_answered", sum(1 for q in qs if q.user_selected_option is not None))),
        )
