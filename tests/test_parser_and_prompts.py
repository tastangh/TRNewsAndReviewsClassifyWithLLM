"""Unit tests for Turkish LLM prompt builder, label parser, and audit CSV."""

import csv
from pathlib import Path

from tr_llm_classifier.cli import main as cli_main
from tr_llm_classifier.config import TRSAV1_LABELS, TTC4900_LABELS
from tr_llm_classifier.parser import LabelExtractor
from tr_llm_classifier.prompts import PromptBuilder


def test_prompt_builder_shot_counts() -> None:
    for ds in ("ttc4900", "trsav1"):
        for shots in (0, 3, 5):
            tpl = PromptBuilder.build(ds, shots)
            assert len(tpl.examples) == shots
            rendered = PromptBuilder.render(tpl, "Örnek metin")
            assert "Örnek metin" in rendered


def test_label_extractor_handles_turkish_diacritics_and_prefixes() -> None:
    ext = LabelExtractor(TTC4900_LABELS)
    assert ext.extract_one('"konu": "sağlık"') == "saglik"
    assert ext.extract_one('### Yanıt:\n"kültür"') == "kultur"
    assert ext.extract_one("irrelevant text") == "unparsed"

    sent_ext = LabelExtractor(TRSAV1_LABELS)
    summary = sent_ext.summarize(["positive", "negative", "neutral", "unparseable"])
    assert summary.valid == 3
    assert summary.parse_rate == 0.75


def test_audit_csv_and_cli() -> None:
    with Path("docs/benchmarks/llm_output_audit.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 18
    assert cli_main(["--mode", "audit"]) == 0
    assert cli_main(["--mode", "prompt", "--dataset", "trsav1", "--shots", "3"]) == 0
