"""CLI for auditing LLM prompt compliance metrics and rendering Turkish prompts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tr_llm_classifier.prompts import PromptBuilder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tr-llm-classifier",
        description="Inspect Turkish LLM classification benchmarks and render zero-/few-shot prompts.",
    )
    parser.add_argument("--mode", choices=["audit", "prompt"], default="audit")
    parser.add_argument("--audit-csv", type=Path, default=Path("docs/benchmarks/llm_output_audit.csv"))
    parser.add_argument("--dataset", choices=["ttc4900", "trsav1"], default="ttc4900")
    parser.add_argument("--shots", type=int, choices=[0, 3, 5], default=3)
    parser.add_argument("--text", type=str, default="Merkez bankası faiz kararını açıkladı.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "audit":
        with args.audit_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        print(f"{'Model':<12} {'Dataset':<8} {'Shot':<6} {'Valid/Total':>12} {'Parse%':>8} {'Top Label'}")
        for r in rows:
            print(
                f"{r['model']:<12} {r['dataset']:<8} {r['shot']:<6} "
                f"{r['valid']}/{r['total']:>5} {float(r['parse_rate'])*100:7.1f}% "
                f"{r['top_label']} ({float(r['top_share'])*100:.1f}%)"
            )
        return 0

    tpl = PromptBuilder.build(args.dataset, args.shots)
    print(PromptBuilder.render(tpl, args.text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
