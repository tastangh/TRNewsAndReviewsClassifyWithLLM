"""Model identifiers, label vocabularies, and inference configuration."""

from dataclasses import dataclass

BENCHMARK_LLMS: dict[str, str] = {
    "ytucosmos": "ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1",
    "verius": "VeriUs/VeriUS-LLM-8b-v0.2",
    "kanarya": "asafaya/kanarya-2b",
}

TTC4900_LABELS: tuple[str, ...] = (
    "siyaset",
    "dunya",
    "ekonomi",
    "kultur",
    "saglik",
    "spor",
    "teknoloji",
)

TRSAV1_LABELS: tuple[str, ...] = (
    "positive",
    "neutral",
    "negative",
)


@dataclass(frozen=True)
class InferenceConfig:
    """Generation hyperparameters for HuggingFace causal LLM classification."""

    model_key: str = "ytucosmos"
    dataset: str = "ttc4900"
    shots: int = 3
    max_new_tokens: int = 24
    temperature: float = 0.0
    batch_size: int = 8
    hf_token_env: str = "HF_TOKEN"
