import re
from dataclasses import dataclass

from .evidence import rank_chunks
from .repository import EvidenceView


@dataclass(frozen=True)
class ContradictionCandidate:
    left_title: str
    right_title: str
    left_text: str
    right_text: str
    reason: str

    def render(self) -> str:
        return (
            f"Potential disagreement ({self.reason}) between {self.left_title} and "
            f"{self.right_title}: {self.left_text} | {self.right_text}"
        )


def detect_contradiction_candidates(
    evidence: list[EvidenceView], *, limit: int = 5
) -> list[ContradictionCandidate]:
    """Find bounded, explainable disagreement candidates without another LLM call."""
    sentences: list[tuple[EvidenceView, str, set[str], set[str], int]] = []
    for item in evidence:
        for sentence in re.split(r"(?<=[。！？.!?])\s+|\n+", item.content):
            sentence = sentence.strip()
            if not 30 <= len(sentence) <= 500:
                continue
            values = set(re.findall(r"(?<!\w)\d+(?:\.\d+)?\s*(?:%|％|倍|ms|s|年)?", sentence))
            polarity = _polarity(sentence)
            if len(values) < 1 and polarity == 0:
                continue
            terms = _terms(sentence)
            if terms:
                sentences.append((item, sentence, values, terms, polarity))

    results: list[ContradictionCandidate] = []
    seen: set[tuple[str, str]] = set()
    for left_index, (left, left_text, left_values, left_terms, left_polarity) in enumerate(
        sentences
    ):
        other_texts = [entry[1] for entry in sentences[left_index + 1 :]]
        for relative, _text, score in rank_chunks(left_text, other_texts, 4):
            right, right_text, right_values, right_terms, right_polarity = sentences[
                left_index + 1 + relative
            ]
            if left.source_id == right.source_id or score < 0.12:
                continue
            shared = left_terms & right_terms
            if len(shared) < 2:
                continue
            reason = ""
            if left_values and right_values and left_values.isdisjoint(right_values):
                reason = "different quantitative values"
            elif left_polarity and right_polarity and left_polarity != right_polarity:
                reason = "opposite directional claims"
            if not reason:
                continue
            key = tuple(sorted((left_text[:120], right_text[:120])))
            if key in seen:
                continue
            seen.add(key)
            results.append(
                ContradictionCandidate(
                    left.title,
                    right.title,
                    left_text[:260],
                    right_text[:260],
                    reason,
                )
            )
            if len(results) >= limit:
                return results
    return results


def _terms(text: str) -> set[str]:
    lowered = text.lower()
    latin = set(re.findall(r"[a-z][a-z0-9_-]{2,}", lowered))
    cjk = re.findall(r"[\u3400-\u9fff]+", lowered)
    bigrams = {
        sequence[index : index + 2]
        for sequence in cjk
        for index in range(max(0, len(sequence) - 1))
    }
    stop = {"this", "that", "with", "from", "were", "have", "研究", "结果", "显示"}
    return (latin | bigrams) - stop


def _polarity(text: str) -> int:
    lowered = text.lower()
    positive = ("increase", "improve", "higher", "增长", "提升", "增加", "优于")
    negative = ("decrease", "decline", "lower", "not improve", "下降", "降低", "减少", "不优于")
    has_positive = any(marker in lowered for marker in positive)
    has_negative = any(marker in lowered for marker in negative)
    if has_positive == has_negative:
        return 0
    return 1 if has_positive else -1
