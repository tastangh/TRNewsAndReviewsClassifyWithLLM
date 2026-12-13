# Turkish News & Reviews Classification with LLMs

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Models](https://img.shields.io/badge/Models-3%20Turkish%20LLMs-005A9C)
![CI](https://github.com/tastangh/TRNewsAndReviewsClassifyWithLLM/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-Unlicensed-lightgrey)

Zero-shot (`0-shot`) and few-shot (`3-shot`, `5-shot`) classification study evaluating three open-weight Turkish causal LLMs — `ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1`, `VeriUs/VeriUS-LLM-8b-v0.2`, and `asafaya/kanarya-2b` — across `maydogan/TRSAv1` (`n=1,000` test reviews, 3 sentiment classes) and `savasy/ttc4900` (`n=980` test articles, 7 news categories). Provides a modular prompt builder, Turkish-diacritic-aware label parser, optional GPU inference runner, and audited compliance metrics across all 18 runs.

## Visual Proof

### Valid Label Compliance Rate Across 0-Shot, 3-Shot, and 5-Shot Prompts
![LLM Label Compliance Rates](docs/assets/llm-label-compliance-rates.png)

### Predicted Class Distribution Comparison (3-Shot: Turkish-Llama-8b-DPO vs. VeriUS-LLM-8b-v0.2)
![Predicted Class Distributions](docs/assets/predicted-class-distributions.png)

## System Architecture

```mermaid
flowchart LR
    A["Datasets<br/>TTC-4900 (7-class) / TRSAv1 (3-class)"] --> B["PromptBuilder<br/>0-shot / 3-shot / 5-shot"]
    B --> C["LLMClassificationRunner<br/>Turkish-Llama-8b / VeriUS-8b / Kanarya-2b"]
    C --> D["LabelExtractor<br/>Turkish Normalization & Parsing"]
    D --> E["Audit CLI & Benchmark CSV<br/>tr-llm-classifier"]
```

## Repository Structure

```text
.
├── .github/workflows/ci.yml
├── docs/
│   ├── assets/
│   │   ├── llm-label-compliance-rates.png
│   │   └── predicted-class-distributions.png
│   └── benchmarks/
│       └── llm_output_audit.csv
├── src/tr_llm_classifier/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── parser.py
│   ├── prompts.py
│   └── runner.py
├── tests/
│   └── test_parser_and_prompts.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -e .
pytest -v

# View audited 18-run compliance summary
PYTHONPATH=src python3 -m tr_llm_classifier.cli --mode audit

# Render a 3-shot Turkish news classification prompt
PYTHONPATH=src python3 -m tr_llm_classifier.cli --mode prompt --dataset ttc4900 --shots 3

# Optional GPU inference dependencies
pip install -e ".[llm]"
export HF_TOKEN="your_huggingface_token"
```

## Verified Results & Benchmarks

Audited directly from the 18 recorded generation logs ([`docs/benchmarks/llm_output_audit.csv`](docs/benchmarks/llm_output_audit.csv)):

| Model | Dataset | 0-Shot Parse% | 3-Shot Parse% | 5-Shot Parse% | Observation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Turkish-Llama-8b-DPO-v0.1` | TRSAv1 (`n=1000`) | **98.9%** | **97.1%** | 93.0% | Skews `negative` (`42.7%–55.2%`) |
| `VeriUS-LLM-8b-v0.2` | TRSAv1 (`n=1000`) | **98.9%** | 94.5% | **95.2%** | Skews `positive` (`42.6%–55.9%`) |
| `Kanarya-2b` (Base LM) | TRSAv1 (`n=1000`) | 0.2% | 0.1% | 0.2% | Continues review text instead of classifying |
| `Turkish-Llama-8b-DPO-v0.1` | TTC-4900 (`n=980`) | **99.6%** | **98.0%** | **98.9%** | Best single-token instruction adherence |
| `VeriUS-LLM-8b-v0.2` | TTC-4900 (`n=980`) | 80.8% | 87.2% | 78.5% | 3-shot yields highest compliance (`87.2%`) |
| `Kanarya-2b` (Base LM) | TTC-4900 (`n=980`) | 99.9% | 0.0% (empty) | 0.0% (empty) | 0-shot collapses to `siyaset` (`70.4%`) |

## Limitations

- **Base vs. Instruction-Tuned Models:** `asafaya/kanarya-2b` is a base causal language model without instruction/DPO alignment, causing near-zero label compliance on TRSAv1 and empty runs on 3-shot/5-shot TTC-4900.
- **Ground-Truth Alignment:** The archived raw JSON outputs store model generations without embedded ground-truth IDs; exact accuracy requires pairing with the deterministic `random_state=42` HuggingFace test splits (`savasy/ttc4900`, `maydogan/TRSAv1`) at runtime.

## License

No `LICENSE` file is currently present in this repository. All rights remain with the author unless an open-source license is added.
