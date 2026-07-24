from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator <= 0:
        return None
    return float(numerator / denominator)


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values))


def clustered_bootstrap_ci(
    rows: Sequence[dict[str, Any]],
    value: str | Callable[[dict[str, Any]], float | None],
    *,
    cluster_key: str = "paper_id",
    iterations: int = 2000,
    confidence: float = 0.95,
    seed: int = 20260724,
) -> dict[str, float | int | None]:
    """Bootstrap whole paper clusters, preserving reviewer observations within papers."""
    getter = value if callable(value) else lambda row: row.get(value)
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cluster = row.get(cluster_key)
        observed = getter(row)
        if cluster is not None and observed is not None:
            clusters[str(cluster)].append(row)
    cluster_ids = sorted(clusters)
    observed_values = [
        float(getter(row))
        for cluster_id in cluster_ids
        for row in clusters[cluster_id]
        if getter(row) is not None
    ]
    if not cluster_ids or not observed_values:
        return {
            "n_clusters": 0,
            "n_observations": 0,
            "estimate": None,
            "low": None,
            "high": None,
        }
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(iterations):
        sampled = [rng.choice(cluster_ids) for _ in cluster_ids]
        values = [
            float(getter(row))
            for cluster_id in sampled
            for row in clusters[cluster_id]
            if getter(row) is not None
        ]
        if values:
            estimates.append(_mean(values))
    alpha = (1.0 - confidence) / 2.0
    return {
        "n_clusters": len(cluster_ids),
        "n_observations": len(observed_values),
        "estimate": _mean(observed_values),
        "low": float(np.quantile(estimates, alpha)) if estimates else None,
        "high": float(np.quantile(estimates, 1.0 - alpha)) if estimates else None,
    }


def paired_clustered_bootstrap_ci(
    rows: Sequence[dict[str, Any]],
    left_key: str,
    right_key: str,
    *,
    cluster_key: str = "paper_id",
    iterations: int = 2000,
    seed: int = 20260724,
) -> dict[str, float | int | None]:
    paired: list[dict[str, Any]] = []
    for row in rows:
        left, right = row.get(left_key), row.get(right_key)
        if left is None or right is None:
            continue
        paired.append(
            {cluster_key: row[cluster_key], "difference": float(left) - float(right)}
        )
    return clustered_bootstrap_ci(
        paired,
        "difference",
        cluster_key=cluster_key,
        iterations=iterations,
        seed=seed,
    )


def holm_correction(p_values: dict[str, float | None]) -> dict[str, float | None]:
    valid = sorted(
        ((name, float(value)) for name, value in p_values.items() if value is not None),
        key=lambda item: item[1],
    )
    corrected: dict[str, float | None] = {name: None for name in p_values}
    running = 0.0
    count = len(valid)
    for index, (name, value) in enumerate(valid):
        adjusted = min(1.0, value * (count - index))
        running = max(running, adjusted)
        corrected[name] = running
    return corrected


def cohen_kappa(left: Sequence[Any], right: Sequence[Any]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    labels = sorted(set(left) | set(right), key=str)
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum(
        (left_counts[label] / len(left)) * (right_counts[label] / len(right))
        for label in labels
    )
    return safe_ratio(observed - expected, 1.0 - expected)


def weighted_kappa(
    left: Sequence[int],
    right: Sequence[int],
    *,
    quadratic: bool = False,
) -> float | None:
    if len(left) != len(right) or not left:
        return None
    labels = sorted(set(left) | set(right))
    if len(labels) <= 1:
        return None
    index = {label: offset for offset, label in enumerate(labels)}
    scale = len(labels) - 1

    def weight(a: int, b: int) -> float:
        distance = abs(index[a] - index[b]) / scale
        return distance**2 if quadratic else distance

    observed = sum(weight(a, b) for a, b in zip(left, right)) / len(left)
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum(
        weight(a, b) * (left_counts[a] / len(left)) * (right_counts[b] / len(right))
        for a in labels
        for b in labels
    )
    if expected == 0:
        return None
    return 1.0 - observed / expected


def krippendorff_alpha(
    ratings: Sequence[Sequence[Any]], *, ordinal: bool = False
) -> float | None:
    """Krippendorff's alpha for units with two or more non-null ratings."""
    units = [[value for value in unit if value is not None] for unit in ratings]
    units = [unit for unit in units if len(unit) >= 2]
    if not units:
        return None
    values = sorted({value for unit in units for value in unit}, key=str)
    if len(values) <= 1:
        return None
    ranks = {value: index for index, value in enumerate(values)}

    def delta(a: Any, b: Any) -> float:
        if not ordinal:
            return 0.0 if a == b else 1.0
        return float((ranks[a] - ranks[b]) ** 2)

    observed_num = observed_den = 0.0
    pooled: list[Any] = []
    for unit in units:
        pooled.extend(unit)
        for i, left in enumerate(unit):
            for j, right in enumerate(unit):
                if i != j:
                    observed_num += delta(left, right)
                    observed_den += 1
    observed = observed_num / observed_den
    expected_num = expected_den = 0.0
    for i, left in enumerate(pooled):
        for j, right in enumerate(pooled):
            if i != j:
                expected_num += delta(left, right)
                expected_den += 1
    expected = expected_num / expected_den if expected_den else 0.0
    if expected == 0:
        return None
    return 1.0 - observed / expected


def span_f1(
    predicted: Iterable[tuple[int, int]],
    reference: Iterable[tuple[int, int]],
) -> dict[str, float | None]:
    """Token-overlap F1 for extracted evidence spans."""
    predicted_tokens = {
        token
        for start, end in predicted
        for token in range(max(0, start), max(start, end))
    }
    reference_tokens = {
        token
        for start, end in reference
        for token in range(max(0, start), max(start, end))
    }
    overlap = len(predicted_tokens & reference_tokens)
    precision = safe_ratio(overlap, len(predicted_tokens))
    recall = safe_ratio(overlap, len(reference_tokens))
    f1 = (
        safe_ratio(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def spearman_rank_correlation(
    left: Sequence[float], right: Sequence[float]
) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    try:
        from scipy.stats import spearmanr

        result = float(spearmanr(left, right).statistic)
        return None if math.isnan(result) else result
    except (ImportError, TypeError, ValueError, AttributeError):
        return None


def restrict_accept_reject_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only ICLR 2024-2026 for calibrated decision comparisons."""
    allowed = {"ICLR2024", "ICLR2025", "ICLR2026"}
    return [row for row in rows if str(row.get("venue_key") or "") in allowed]


def paired_system_comparisons(
    rows: Sequence[dict[str, Any]],
    *,
    metric: str,
    baseline_system: str = "human",
    system_key: str = "system",
    paper_key: str = "paper_id",
    iterations: int = 2000,
    seed: int = 20260724,
) -> list[dict[str, Any]]:
    """Paired paper-level system differences with sign-flip p-values and Holm correction."""
    by_paper: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get(metric) is None or row.get(paper_key) is None:
            continue
        by_paper[str(row[paper_key])][str(row.get(system_key))].append(
            float(row[metric])
        )
    systems = sorted(
        {
            system
            for values in by_paper.values()
            for system in values
            if system != baseline_system
        }
    )
    rng = random.Random(seed)
    results: list[dict[str, Any]] = []
    p_values: dict[str, float | None] = {}
    for system in systems:
        differences: list[dict[str, Any]] = []
        for paper_id, values in by_paper.items():
            if baseline_system not in values or system not in values:
                continue
            baseline = _mean(values[baseline_system])
            candidate = _mean(values[system])
            differences.append(
                {paper_key: paper_id, "difference": candidate - baseline}
            )
        interval = clustered_bootstrap_ci(
            differences,
            "difference",
            cluster_key=paper_key,
            iterations=iterations,
            seed=seed,
        )
        observed = (
            abs(float(interval["estimate"]))
            if interval["estimate"] is not None
            else None
        )
        if not differences or observed is None:
            p_value = None
        else:
            extreme = 0
            raw = [row["difference"] for row in differences]
            for _ in range(iterations):
                permuted = abs(_mean([value * rng.choice((-1, 1)) for value in raw]))
                extreme += permuted >= observed
            p_value = (extreme + 1) / (iterations + 1)
        p_values[system] = p_value
        results.append(
            {
                "system": system,
                "baseline": baseline_system,
                "metric": metric,
                "p_value": p_value,
                **interval,
            }
        )
    corrected = holm_correction(p_values)
    for result in results:
        result["p_value_holm"] = corrected[result["system"]]
    return results
