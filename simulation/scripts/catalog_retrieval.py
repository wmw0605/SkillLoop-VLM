"""Deterministic lexical retrieval for skill cards and recovery templates."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Iterable


_LATIN_TOKEN = re.compile(r"[a-z0-9_]+")
_CJK_RUN = re.compile(r"[\u3400-\u9fff]+")


def _flatten_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(
            f"{_flatten_text(key)} {_flatten_text(item)}" for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return " ".join(_flatten_text(item) for item in value)
    if value is None:
        return ""
    return str(value)


def _terms(text: str) -> list[str]:
    normalized = text.lower()
    terms = _LATIN_TOKEN.findall(normalized)
    for run in _CJK_RUN.findall(normalized):
        terms.extend(run)
        for width in (2, 3):
            terms.extend(run[index:index + width] for index in range(len(run) - width + 1))
    return terms


def _exact_phrases(entry: dict[str, Any]) -> Iterable[str]:
    for key in ("action", "failure_type", "name"):
        value = entry.get(key)
        if isinstance(value, str):
            yield value
    for key in ("aliases", "trigger_signals"):
        value = entry.get(key, [])
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    yield item


def retrieve_entries(
    query: str,
    entries: list[dict[str, Any]],
    top_k: int,
) -> list[tuple[dict[str, Any], float]]:
    """Rank catalog entries with TF-IDF cosine plus exact alias/action boosts."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not entries:
        return []

    query_terms = Counter(_terms(query))
    document_terms = [Counter(_terms(_flatten_text(entry))) for entry in entries]
    document_frequency: Counter[str] = Counter()
    for counts in document_terms:
        document_frequency.update(counts.keys())

    count = len(entries)
    idf = {
        term: math.log((count + 1.0) / (frequency + 1.0)) + 1.0
        for term, frequency in document_frequency.items()
    }
    default_idf = math.log(count + 1.0) + 1.0

    def weighted(counter: Counter[str]) -> dict[str, float]:
        return {
            term: (1.0 + math.log(frequency)) * idf.get(term, default_idf)
            for term, frequency in counter.items()
            if frequency > 0
        }

    query_vector = weighted(query_terms)
    query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
    normalized_query = re.sub(r"\s+", "", query.lower())
    ranked: list[tuple[int, dict[str, Any], float]] = []

    for index, (entry, counts) in enumerate(zip(entries, document_terms)):
        document_vector = weighted(counts)
        document_norm = math.sqrt(sum(value * value for value in document_vector.values()))
        dot = sum(
            query_vector.get(term, 0.0) * value
            for term, value in document_vector.items()
        )
        cosine = dot / (query_norm * document_norm) if query_norm and document_norm else 0.0

        exact_boost = 0.0
        for phrase in _exact_phrases(entry):
            normalized_phrase = re.sub(r"\s+", "", phrase.lower())
            if len(normalized_phrase) >= 2 and normalized_phrase in normalized_query:
                exact_boost += 1.0
        score = cosine + exact_boost
        ranked.append((index, entry, score))

    ranked.sort(key=lambda item: (-item[2], item[0]))
    return [(entry, float(score)) for _, entry, score in ranked[: min(top_k, count)]]


def retrieval_records(
    hits: list[tuple[dict[str, Any], float]],
    id_field: str = "id",
) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "id": entry.get(id_field, ""),
            "score": round(score, 8),
        }
        for rank, (entry, score) in enumerate(hits, start=1)
    ]


def catalog_text_length(entries: list[dict[str, Any]]) -> int:
    return len(json.dumps(entries, ensure_ascii=False, separators=(",", ":")))
