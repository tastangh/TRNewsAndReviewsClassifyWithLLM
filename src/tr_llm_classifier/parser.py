"""Turkish-aware output normalization and target-label extraction from raw LLM text."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

TR_ASCII_MAP = str.maketrans(
    {"ü": "u", "ğ": "g", "ş": "s", "ı": "i", "ö": "o", "ç": "c", "İ": "i"}
)


@dataclass(frozen=True)
class ParseSummary:
    """Label compliance statistics over a batch of raw LLM completions."""

    total: int
    valid: int
    parse_rate: float
    distribution: dict[str, int]


class LabelExtractor:
    """Extracts canonical target labels from unconstrained LLM generation strings."""

    def __init__(self, allowed_labels: tuple[str, ...]) -> None:
        self.allowed = {self.normalize(lbl) for lbl in allowed_labels}

    @staticmethod
    def normalize(text: str) -> str:
        return str(text).translate(TR_ASCII_MAP).lower()

    def extract_one(self, raw_output: str) -> str:
        norm = self.normalize(raw_output)
        if "yanit:" in norm:
            norm = norm.split("yanit:")[-1]
        for token in re.findall(r"[a-z]+", norm):
            if token in self.allowed:
                return token
        return "unparsed"

    def summarize(self, outputs: list[str]) -> ParseSummary:
        parsed = [self.extract_one(item) for item in outputs]
        counts = Counter(p for p in parsed if p != "unparsed")
        valid = sum(counts.values())
        total = len(outputs)
        return ParseSummary(
            total=total,
            valid=valid,
            parse_rate=(valid / total) if total else 0.0,
            distribution=dict(counts),
        )
