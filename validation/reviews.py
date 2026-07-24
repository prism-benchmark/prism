from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _text_parts(payload: dict[str, Any]) -> list[str]:
    preferred = (
        "summary",
        "Summary",
        "strengths",
        "Strengths",
        "weaknesses",
        "Weaknesses",
        "questions",
        "Questions",
        "limitations",
        "Limitations",
        "review",
        "content",
        "text",
    )
    parts: list[str] = []
    for key in preferred:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return parts


def review_object_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, list):
        return "\n\n".join(filter(None, (review_object_text(item) for item in payload)))
    if not isinstance(payload, dict):
        return ""
    direct = payload.get("full_review")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    generated = payload.get("generated_review")
    if generated is not None:
        generated_text = review_object_text(generated)
        if generated_text:
            return generated_text
    reviews = payload.get("reviews")
    if isinstance(reviews, list):
        reviews_text = review_object_text(reviews)
        if reviews_text:
            return reviews_text
    return "\n\n".join(_text_parts(payload))


def load_review_observations(path: Path, source: str) -> list[dict[str, str]]:
    if path.suffix == ".txt":
        text = path.read_text(encoding="utf-8").strip()
        return (
            [{"source_id": source, "reviewer_id": source, "text": text}] if text else []
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if source == "human_reviews":
        observations: list[dict[str, str]] = []
        for index, review in enumerate(payload.get("reviews") or [], 1):
            text = review_object_text(review)
            if text:
                observations.append(
                    {
                        "source_id": source,
                        "reviewer_id": f"human_{index}",
                        "text": text,
                    }
                )
        return observations
    text = review_object_text(payload)
    return [{"source_id": source, "reviewer_id": source, "text": text}] if text else []
