from __future__ import annotations

import math
import re
from collections.abc import Iterable
from statistics import median
from typing import Any

from .constants import VALID_SEVERITIES
from .statistics import safe_ratio

SEVERITY_WEIGHT = {"critical": 2.0, "minor": 1.0}


def normalize_source_id(source: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(source).strip().lower()).strip("_")
    aliases = {
        "llm": "llm_reviewer",
        "llm_reviewer": "llm_reviewer",
        "sea": "llm_reviewer",
    }
    return aliases.get(value, value)


def source_mentions(raw_arguments: dict[str, Any]) -> dict[str, str]:
    mentions: dict[str, str] = {}
    for source, quote in raw_arguments.items():
        if isinstance(quote, str) and quote.strip():
            mentions[normalize_source_id(source)] = quote.strip()
    return mentions


def canonical_flaws(record: dict[str, Any]) -> list[dict[str, Any]]:
    evaluations = record.get("evaluations_json") or record.get("evaluations") or {}
    if "evaluations" in evaluations:
        evaluations = evaluations["evaluations"]
    flaws_payload = record.get("micro_flaws_json")
    if flaws_payload is None:
        flaws_payload = record.get("micro_flaws")
    if isinstance(flaws_payload, dict):
        flaws = flaws_payload.get("micro_flaws") or []
    elif isinstance(flaws_payload, list):
        flaws = flaws_payload
    else:
        flaws = record.get("flaws") or []
    result: list[dict[str, Any]] = []
    for flaw in flaws:
        flaw_id = flaw.get("flaw_id") or flaw.get("id")
        evaluation = (
            evaluations.get(flaw_id, {}) if isinstance(evaluations, dict) else {}
        )
        valid = evaluation.get("is_valid", flaw.get("is_valid", True))
        severity = str(evaluation.get("severity") or flaw.get("severity") or "").lower()
        if not flaw_id or valid is not True or severity not in VALID_SEVERITIES:
            continue
        result.append(
            {
                "flaw_id": str(flaw_id),
                "severity": severity,
                "mentions": source_mentions(
                    flaw.get("raw_arguments") or flaw.get("mentions") or {}
                ),
            }
        )
    return result


def _ordered_detections(
    flaws: list[dict[str, Any]],
    reviewer_id: str,
    review_text: str | None,
) -> list[str]:
    reviewer_id = normalize_source_id(reviewer_id)
    positioned: list[tuple[int, str]] = []
    missing_position = 10**12
    for flaw in flaws:
        quote = flaw["mentions"].get(reviewer_id)
        if not quote:
            continue
        position = missing_position
        if review_text:
            exact = review_text.find(quote)
            if exact >= 0:
                position = exact
            else:
                folded = review_text.lower().find(quote.lower())
                if folded >= 0:
                    position = folded
        positioned.append((position, flaw["flaw_id"]))
    positioned.sort(key=lambda item: (item[0], item[1]))
    return [flaw_id for _, flaw_id in positioned]


def _recall_at_k(order: list[str], reference: set[str], k: int) -> float | None:
    return safe_ratio(len(set(order[:k]) & reference), len(reference))


def leave_one_reviewer_out_metrics(
    record: dict[str, Any],
    reviewer_id: str,
    *,
    review_text: str | None = None,
    matched_budget: int | None = None,
) -> dict[str, Any]:
    """Compute reference-agreement metrics with the target source excluded."""
    target = normalize_source_id(reviewer_id)
    flaws = canonical_flaws(record)
    sources = sorted({source for flaw in flaws for source in flaw["mentions"]})
    other_sources = [source for source in sources if source != target]
    reference_flaws = {
        flaw["flaw_id"]: flaw
        for flaw in flaws
        if any(source in flaw["mentions"] for source in other_sources)
    }
    detected_flaws = {
        flaw["flaw_id"]: flaw for flaw in flaws if target in flaw["mentions"]
    }
    matched = set(reference_flaws) & set(detected_flaws)
    order = _ordered_detections(flaws, target, review_text)

    by_severity: dict[str, dict[str, float | int | None]] = {}
    for severity in ("critical", "minor"):
        reference_ids = {
            flaw_id
            for flaw_id, flaw in reference_flaws.items()
            if flaw["severity"] == severity
        }
        detected_ids = {
            flaw_id
            for flaw_id, flaw in detected_flaws.items()
            if flaw["severity"] == severity
        }
        matched_ids = reference_ids & detected_ids
        denominator_sources = len(other_sources)
        weights = {
            flaw_id: safe_ratio(
                sum(source in flaw["mentions"] for source in other_sources),
                denominator_sources,
            )
            for flaw_id, flaw in reference_flaws.items()
            if flaw["severity"] == severity
        }
        weight_denominator = sum(
            value for value in weights.values() if value is not None
        )
        weight_numerator = sum(
            value
            for flaw_id, value in weights.items()
            if flaw_id in matched_ids and value is not None
        )
        by_severity[severity] = {
            "reference_count": len(reference_ids),
            "detected_count": len(detected_ids),
            "matched_count": len(matched_ids),
            "recall": safe_ratio(len(matched_ids), len(reference_ids)),
            "consensus_weighted_recall": safe_ratio(
                weight_numerator, weight_denominator
            ),
        }

    precision = safe_ratio(len(matched), len(detected_flaws))
    recall = safe_ratio(len(matched), len(reference_flaws))
    f1 = (
        safe_ratio(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )
    severity_detected_weight = sum(
        SEVERITY_WEIGHT[flaw["severity"]] for flaw in detected_flaws.values()
    )
    severity_matched_weight = sum(
        SEVERITY_WEIGHT[reference_flaws[flaw_id]["severity"]] for flaw_id in matched
    )
    token_count = len(re.findall(r"\S+", review_text or ""))
    result = {
        "reviewer_id": reviewer_id,
        "reference_source_count": len(other_sources),
        "reference_count": len(reference_flaws),
        "detected_count": len(detected_flaws),
        "matched_count": len(matched),
        "critical_recall": by_severity["critical"]["recall"],
        "minor_recall": by_severity["minor"]["recall"],
        "critical_consensus_weighted_recall": by_severity["critical"][
            "consensus_weighted_recall"
        ],
        "minor_consensus_weighted_recall": by_severity["minor"][
            "consensus_weighted_recall"
        ],
        "reference_agreement_precision": precision,
        "reference_agreement_recall": recall,
        "reference_agreement_f1": f1,
        "recall_at_1": _recall_at_k(order, set(reference_flaws), 1),
        "recall_at_3": _recall_at_k(order, set(reference_flaws), 3),
        "recall_at_5": _recall_at_k(order, set(reference_flaws), 5),
        "flaws_per_1000_tokens": (
            1000.0 * len(detected_flaws) / token_count if token_count else None
        ),
        "severity_weighted_precision": safe_ratio(
            severity_matched_weight, severity_detected_weight
        ),
        "ordered_flaw_ids": order,
        "unique_valid_findings": sorted(set(detected_flaws) - set(reference_flaws)),
        "precision_interpretation": "reference_agreement",
    }
    if matched_budget is not None:
        result["matched_budget"] = matched_budget
        result["matched_budget_recall"] = _recall_at_k(
            order, set(reference_flaws), matched_budget
        )
    return result


def median_human_flaw_count(
    record: dict[str, Any], human_ids: Iterable[str] | None = None
) -> int:
    flaws = canonical_flaws(record)
    if human_ids is None:
        human_ids = sorted(
            {
                source
                for flaw in flaws
                for source in flaw["mentions"]
                if source.startswith("human_")
            }
        )
    counts = [
        sum(normalize_source_id(reviewer_id) in flaw["mentions"] for flaw in flaws)
        for reviewer_id in human_ids
    ]
    return math.floor(median(counts) + 0.5) if counts else 0
