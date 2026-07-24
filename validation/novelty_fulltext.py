from __future__ import annotations

import io
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .io import sha256_bytes, write_jsonl


def _pdf_url(candidate: dict[str, Any]) -> str | None:
    value = (
        candidate.get("openAccessPdf")
        or candidate.get("open_access_pdf")
        or candidate.get("open_access_pdf_url")
    )
    if isinstance(value, dict):
        value = value.get("url")
    return str(value).strip() if isinstance(value, str) and value.strip() else None


def normalize_fulltext_inputs(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Expand normalized Task 1/2/3 bundles into one row per novelty claim."""
    expanded: list[dict[str, Any]] = []
    for record in records:
        if isinstance(record.get("candidates"), list) or isinstance(
            record.get("related_works"), list
        ):
            expanded.append(record)
            continue
        task1 = record.get("task1") or {}
        task2 = record.get("task2") or {}
        task3 = record.get("task3") or {}
        claims = (task1.get("review") or {}).get("novelty_claims") or []
        candidates = task2.get("candidate_pool_top30") or []
        abstract_verdicts = {
            str(item.get("review_sentence_id")): item
            for item in task3.get("aggregated") or []
            if isinstance(item, dict)
        }
        for claim in claims:
            if not isinstance(claim, dict) or not str(claim.get("text") or "").strip():
                continue
            claim_id = str(claim.get("claim_id") or "")
            previous = abstract_verdicts.get(claim_id) or {}
            expanded.append(
                {
                    "paper_id": record.get("paper_id"),
                    "review_type": record.get("review_type"),
                    "conference": record.get("conference"),
                    "claim_id": claim_id,
                    "claim": claim["text"],
                    "candidates": [
                        {
                            **candidate,
                            "verification": previous.get("label")
                            or previous.get("final_label"),
                        }
                        for candidate in candidates
                        if isinstance(candidate, dict)
                    ],
                }
            )
    return expanded


def cache_pdf_bytes(data: bytes, cache_dir: Path) -> tuple[str, Path]:
    checksum = sha256_bytes(data)
    path = cache_dir / "pdf" / f"{checksum}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha256_bytes(path.read_bytes()) != checksum:
        raise ValueError(f"cached PDF checksum mismatch: {path}")
    if not path.exists():
        path.write_bytes(data)
    return checksum, path


def extract_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join(
        (page.extract_text() or "").strip() for page in reader.pages
    ).strip()


def cache_extracted_text(checksum: str, text: str, cache_dir: Path) -> Path:
    path = cache_dir / "text" / f"{checksum}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    return path


def select_relevant_passages(
    claim: str,
    text: str,
    *,
    limit: int = 3,
    max_chars: int = 2400,
) -> list[str]:
    claim_terms = set(re.findall(r"[a-z0-9]{3,}", claim.lower()))
    paragraphs = [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]
    if len(paragraphs) <= 1:
        paragraphs = [
            re.sub(r"\s+", " ", sentence).strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]
    ranked: list[tuple[float, int, str]] = []
    for index, paragraph in enumerate(paragraphs):
        terms = set(re.findall(r"[a-z0-9]{3,}", paragraph.lower()))
        overlap = len(claim_terms & terms)
        score = overlap / max(1, len(claim_terms))
        ranked.append((score, -index, paragraph[:max_chars]))
    ranked.sort(reverse=True)
    return [paragraph for _, _, paragraph in ranked[:limit]]


def _default_fetch(url: str, timeout: float) -> bytes:
    import requests

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content


def process_fulltext_candidates(
    records: list[dict[str, Any]],
    output_path: Path,
    cache_dir: Path,
    *,
    top_k: int = 3,
    timeout: float = 30.0,
    offline: bool = False,
    fetch: Callable[[str, float], bytes] | None = None,
    verify: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    fetch = fetch or _default_fetch
    rows: list[dict[str, Any]] = []
    for record in records:
        claim = str(record.get("claim") or record.get("claim_text") or "")
        candidates = record.get("candidates") or record.get("related_works") or []
        for rank, candidate in enumerate(candidates[:top_k], 1):
            candidate = dict(candidate)
            url = _pdf_url(candidate)
            abstract = str(candidate.get("abstract") or "")
            evidence_scope = "abstract_only"
            failure_reason: str | None = None
            checksum: str | None = None
            passages: list[str] = []
            if not url:
                failure_reason = "openAccessPdf_unavailable"
            elif offline:
                failure_reason = "offline_mode"
            else:
                try:
                    data = fetch(url, timeout)
                    checksum, _ = cache_pdf_bytes(data, cache_dir)
                    text_path = cache_dir / "text" / f"{checksum}.txt"
                    if text_path.is_file():
                        text = text_path.read_text(encoding="utf-8")
                    else:
                        text = extract_pdf_text(data)
                        if not text.strip():
                            raise ValueError("PDF text extraction returned empty text")
                        cache_extracted_text(checksum, text, cache_dir)
                    passages = select_relevant_passages(claim, text)
                    if not passages:
                        raise ValueError("no claim-relevant passages selected")
                    evidence_scope = "full_text"
                # Fetchers and PDF parsers use unrelated exception types; all
                # retrieval failures intentionally become explicit fallbacks.
                except Exception as exc:  # noqa: BLE001
                    failure_reason = f"{type(exc).__name__}: {exc}"
            if evidence_scope == "abstract_only":
                passages = [abstract] if abstract.strip() else []
                if not passages and failure_reason is None:
                    failure_reason = "abstract_unavailable"
            verification_input = {
                "paper_id": record.get("paper_id"),
                "claim_id": record.get("claim_id"),
                "claim": claim,
                "candidate_id": candidate.get("paperId")
                or candidate.get("paper_id")
                or candidate.get("cand_id"),
                "candidate_rank": rank,
                "evidence_scope": evidence_scope,
                "evidence": passages,
            }
            verification = verify(verification_input) if verify else None
            rows.append(
                {
                    **verification_input,
                    "open_access_pdf_url": url,
                    "pdf_sha256": checksum,
                    "failure_reason": failure_reason,
                    "abstract_only_conclusion": candidate.get("verification")
                    or candidate.get("label"),
                    "fulltext_conclusion": verification,
                }
            )
    write_jsonl(output_path, rows)
    return rows
