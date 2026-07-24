from __future__ import annotations

from collections import defaultdict
from typing import Any

from .statistics import clustered_bootstrap_ci


def _depth_metrics(arguments: list[dict[str, Any]]) -> dict[str, float | int]:
    total = len(arguments)
    premises = [argument for argument in arguments if argument.get("role") == "Premise"]
    r_premise = len(premises) / total if total else 0.0
    grounding = [
        float(argument.get("grounding_score"))
        for argument in premises
        if isinstance(argument.get("grounding_score"), (int, float))
    ]
    s_depth = sum(grounding) / len(grounding) if grounding else 0.0
    harmonic = (
        2 * r_premise * s_depth / (r_premise + s_depth) if r_premise + s_depth else 0.0
    )
    return {
        "r_premise": r_premise,
        "s_depth": s_depth,
        "combined": harmonic,
        "num_arguments": total,
        "num_premises": len(premises),
    }


def individual_human_observations(
    records: list[dict[str, Any]],
    *,
    aspect: str,
    venue_key: str | None = None,
) -> list[dict[str, Any]]:
    """Keep every human review as an observation instead of selecting Human_1."""
    observations: list[dict[str, Any]] = []
    for record in records:
        paper_id = record.get("paper_id")
        if not paper_id:
            continue
        if aspect == "constructiveness":
            entries = [
                (review.get("reviewer_id"), review.get("metrics"))
                for review in record.get("reviewers") or []
                if isinstance(review, dict)
            ]
        elif aspect == "depth":
            if isinstance(record.get("reviewers"), dict):
                entries = list(record["reviewers"].items())
            else:
                entries = [
                    (reviewer_id, _depth_metrics(arguments))
                    for reviewer_id, arguments in (
                        record.get("reviews_analysis") or {}
                    ).items()
                    if str(reviewer_id).lower().startswith("human")
                    and isinstance(arguments, list)
                ]
        else:
            raise ValueError(f"unsupported human aspect: {aspect}")
        for reviewer_id, metrics in entries:
            if not str(reviewer_id or "").lower().startswith("human") or not isinstance(
                metrics, dict
            ):
                continue
            row = {
                "paper_id": str(paper_id),
                "venue_key": venue_key
                or record.get("venue_key")
                or record.get("conference"),
                "reviewer_id": str(reviewer_id),
                "aspect": aspect,
            }
            row.update(
                {
                    key: float(value)
                    for key, value in metrics.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
            )
            observations.append(row)
    return observations


def paper_level_human_means(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in observations:
        grouped[(row["paper_id"], row["aspect"])].append(row)
    means: list[dict[str, Any]] = []
    reserved = {"paper_id", "venue_key", "reviewer_id", "aspect"}
    for (paper_id, aspect), rows in sorted(grouped.items()):
        metric_keys = sorted(
            {
                key
                for row in rows
                for key, value in row.items()
                if key not in reserved and isinstance(value, (int, float))
            }
        )
        result: dict[str, Any] = {
            "paper_id": paper_id,
            "venue_key": rows[0].get("venue_key"),
            "aspect": aspect,
            "human_reviewer_count": len(rows),
        }
        for key in metric_keys:
            values = [float(row[key]) for row in rows if row.get(key) is not None]
            result[key] = sum(values) / len(values) if values else None
        means.append(result)
    return means


def human_metric_intervals(
    observations: list[dict[str, Any]],
    *,
    iterations: int = 2000,
    seed: int = 20260724,
) -> list[dict[str, Any]]:
    reserved = {"paper_id", "venue_key", "reviewer_id", "aspect"}
    metric_keys = sorted(
        {
            key
            for row in observations
            for key, value in row.items()
            if key not in reserved and isinstance(value, (int, float))
        }
    )
    return [
        {
            "aspect": observations[0]["aspect"] if observations else None,
            "metric": metric,
            **clustered_bootstrap_ci(
                observations,
                metric,
                iterations=iterations,
                seed=seed,
            ),
        }
        for metric in metric_keys
    ]
