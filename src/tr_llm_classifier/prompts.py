"""Zero-shot and few-shot Turkish prompt construction for TTC-4900 and TRSAv1."""

from __future__ import annotations

from dataclasses import dataclass

from tr_llm_classifier.config import TRSAV1_LABELS, TTC4900_LABELS


@dataclass(frozen=True)
class PromptTemplate:
    """Structured prompt specification for a classification task."""

    dataset: str
    shots: int
    system_instruction: str
    allowed_labels: tuple[str, ...]
    examples: tuple[tuple[str, str], ...]


TTC4900_EXAMPLES: tuple[tuple[str, str], ...] = (
    ("Parti genel merkezinde anayasa teklifi ve dış politika üzerine basın toplantısı düzenlendi.", "siyaset"),
    ("Uyku apnesi olan hastalarda kalp ve kanser riskinin arttığı klinik araştırmada belirtildi.", "saglik"),
    ("Formula 1 yarışında güvenlik aracı periyodunda ön kanadı hasar gören pilot pite girdi.", "spor"),
    ("Almanya parlamentosu NATO hava savunma bataryalarının konuşlandırılmasını görüşecek.", "dunya"),
    ("Londra Türk Filmleri Festivali sinema programı şubat ayına ertelendi.", "kultur"),
)

TRSAV1_EXAMPLES: tuple[tuple[str, str], ...] = (
    ("Gerçekten görseldeki gibi değil çok küçük ve kalitesiz geldi, tavsiye etmem.", "negative"),
    ("Kargo çok hızlı ulaştı, kokusu hoş ve paketleme gayet iyiydi.", "positive"),
    ("Beklediğimden küçük geldi ama işlevi fena değil, ortalama bir ürün.", "neutral"),
    ("Tırnak yüzeyini pürüzsüzleştiriyor, çok memnun kaldım.", "positive"),
    ("Fiyatı uygun ancak diğer çeşitlerine göre daha az beğendim.", "neutral"),
)


class PromptBuilder:
    """Builds deterministic 0-shot, 3-shot, and 5-shot prompts."""

    @staticmethod
    def build(dataset: str, shots: int = 0) -> PromptTemplate:
        if dataset not in {"ttc4900", "trsav1"}:
            raise ValueError(f"Unsupported dataset: {dataset}")
        if shots not in {0, 3, 5}:
            raise ValueError(f"Unsupported shot count: {shots} (expected 0, 3, or 5)")

        if dataset == "ttc4900":
            labels = TTC4900_LABELS
            pool = TTC4900_EXAMPLES
            instruction = (
                "Verilen Türkçe haber metninin konusunu yalnızca tek kelime olarak döndür. "
                f"Seçenekler: {', '.join(labels)}."
            )
        else:
            labels = TRSAV1_LABELS
            pool = TRSAV1_EXAMPLES
            instruction = (
                "Verilen Türkçe ürün yorumunun duygu durumunu yalnızca tek kelime olarak döndür. "
                f"Seçenekler: {', '.join(labels)}."
            )

        return PromptTemplate(
            dataset=dataset,
            shots=shots,
            system_instruction=instruction,
            allowed_labels=labels,
            examples=pool[:shots],
        )

    @staticmethod
    def render(template: PromptTemplate, text: str) -> str:
        lines = [f"### Talimat:\n{template.system_instruction}"]
        if template.examples:
            lines.append("\n### Örnekler:")
            for ex_text, ex_label in template.examples:
                lines.append(f"Metin: {ex_text}\nYanıt: {ex_label}")
        lines.append(f"\n### Girdi:\n{text}\n\n### Yanıt:")
        return "\n".join(lines)
