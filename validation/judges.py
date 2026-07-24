from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .io import canonical_json, content_hash, read_json, write_json, write_jsonl
from .statistics import (
    clustered_bootstrap_ci,
    spearman_rank_correlation,
)


@dataclass(frozen=True)
class JudgeSpec:
    name: str
    provider: str
    deployment_id: str
    model: str
    config: dict[str, Any]

    def public_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "deployment_id": self.deployment_id,
            "model": self.model,
        }


def validate_judge_specs(specs: Iterable[JudgeSpec]) -> list[JudgeSpec]:
    result = list(specs)
    required = {"gemini", "mimo", "gpt-4o"}
    names = {spec.name for spec in result}
    missing = required - names
    if missing:
        raise ValueError(f"missing required judges: {', '.join(sorted(missing))}")
    for spec in result:
        if not spec.provider.strip() or not spec.deployment_id.strip():
            raise ValueError(f"judge {spec.name} does not have a pinned deployment ID")
        if spec.deployment_id.lower() in {"latest", "default", "auto"}:
            raise ValueError(f"judge {spec.name} uses an unpinned deployment alias")
    return result


def prompt_cache_key(
    input_item: dict[str, Any],
    prompt_hash: str,
    provider: str,
    deployment_id: str,
) -> str:
    return content_hash(
        {
            "input_hash": content_hash(input_item),
            "prompt_hash": prompt_hash,
            "provider": provider,
            "deployment_id": deployment_id,
        }
    )


def mask_metadata(item: dict[str, Any]) -> dict[str, Any]:
    masked = json.loads(json.dumps(item))
    metadata = masked.get("metadata")
    if isinstance(metadata, dict):
        for key in (
            "title",
            "authors",
            "author",
            "venue",
            "conference",
            "doi",
            "arxiv_id",
            "citation_ids",
        ):
            if key in metadata:
                metadata[key] = "<masked>"
    for key in ("title", "authors", "author", "venue", "conference"):
        if key in masked:
            masked[key] = "<masked>"
    for key in ("paper_text", "content", "prompt"):
        value = masked.get(key)
        if isinstance(value, str):
            value = re.sub(
                r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b",
                "<masked-doi>",
                value,
                flags=re.IGNORECASE,
            )
            value = re.sub(
                r"\barXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?\b",
                "<masked-arxiv>",
                value,
                flags=re.IGNORECASE,
            )
            masked[key] = value
    return masked


def _parse_response(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        payload = raw
    else:
        text = str(raw).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        payload = json.loads(text)
    score = float(payload["score"])
    label = str(payload["label"]).strip().lower()
    if score < -2 or score > 2:
        raise ValueError(f"judge score outside [-2, 2]: {score}")
    if label not in {"supported", "partial", "unsupported"}:
        raise ValueError(f"invalid judge label: {label}")
    return {
        "score": score,
        "label": label,
        "explanation": str(payload.get("explanation") or "").strip(),
    }


def _mock_response(item: dict[str, Any], spec: JudgeSpec) -> dict[str, Any]:
    bucket = int(content_hash({"item": item, "judge": spec.deployment_id})[:8], 16) % 5
    score = float(bucket - 2)
    label = "supported" if score > 0 else ("partial" if score == 0 else "unsupported")
    return {
        "score": score,
        "label": label,
        "explanation": "deterministic mock response",
    }


def run_judges(
    items: list[dict[str, Any]],
    specs: Iterable[JudgeSpec],
    *,
    prompt: str,
    cache_dir: Path,
    client_factory: Callable[[JudgeSpec], Any] | None = None,
    mock: bool = False,
    masked: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    specs = validate_judge_specs(specs)
    prompt_hash = content_hash(prompt)
    results: list[dict[str, Any]] = []
    cache_hits = calls = failures = 0
    clients: dict[str, Any] = {}
    for original in items:
        item = mask_metadata(original) if masked else original
        item_id = str(item.get("item_id") or item.get("id") or "")
        if not item_id:
            raise ValueError("every judge input requires item_id")
        for spec in specs:
            cache_key = prompt_cache_key(
                item, prompt_hash, spec.provider, spec.deployment_id
            )
            cache_path = (
                cache_dir
                / spec.provider
                / spec.deployment_id.replace("/", "_")
                / f"{cache_key}.json"
            )
            if cache_path.is_file():
                cached = read_json(cache_path)
                result = cached["result"]
                cache_hits += 1
            else:
                try:
                    if mock:
                        result = _mock_response(item, spec)
                    else:
                        if client_factory is None:
                            raise ValueError(
                                "client_factory is required for live judge runs"
                            )
                        client = clients.setdefault(spec.name, client_factory(spec))
                        user_prompt = str(item.get("prompt") or canonical_json(item))
                        raw = client.generate_text(
                            prompt,
                            user_prompt,
                            response_format={"type": "json_object"},
                            temperature=0,
                            model=spec.deployment_id,
                        )
                        result = _parse_response(raw)
                    write_json(
                        cache_path,
                        {
                            "cache_key": cache_key,
                            "input_hash": content_hash(item),
                            "prompt_hash": prompt_hash,
                            "provider": spec.provider,
                            "deployment_id": spec.deployment_id,
                            "result": result,
                        },
                    )
                    calls += 1
                # Provider SDKs expose different exception hierarchies. This is
                # the per-item resumability boundary, so every call failure is
                # serialized without aborting unrelated cached work.
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    results.append(
                        {
                            "item_id": item_id,
                            "paper_id": item.get("paper_id"),
                            "system": item.get("system"),
                            "cohort": item.get("cohort"),
                            "judge": spec.name,
                            "provider": spec.provider,
                            "deployment_id": spec.deployment_id,
                            "masked_metadata": masked,
                            "error": str(exc),
                        }
                    )
                    continue
            results.append(
                {
                    "item_id": item_id,
                    "paper_id": item.get("paper_id"),
                    "system": item.get("system"),
                    "cohort": item.get("cohort"),
                    "judge": spec.name,
                    "provider": spec.provider,
                    "deployment_id": spec.deployment_id,
                    "masked_metadata": masked,
                    **result,
                }
            )
    return results, {
        "cache_hits": cache_hits,
        "model_calls": calls,
        "failures": failures,
    }


def judge_sensitivity_report(
    rows: list[dict[str, Any]],
    *,
    seed: int = 20260724,
    iterations: int = 2000,
) -> dict[str, Any]:
    valid = [row for row in rows if row.get("score") is not None]
    by_judge_item: dict[str, dict[str, float]] = defaultdict(dict)
    by_judge_system: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    item_labels: dict[str, set[str]] = defaultdict(set)
    for row in valid:
        judge = str(row["judge"])
        item_id = str(row["item_id"])
        by_judge_item[judge][item_id] = float(row["score"])
        by_judge_system[judge][str(row.get("system") or "unknown")].append(
            float(row["score"])
        )
        item_labels[item_id].add(str(row["label"]))

    judges = sorted(by_judge_item)
    correlations: list[dict[str, Any]] = []
    score_shifts: list[dict[str, Any]] = []
    for left_index, left in enumerate(judges):
        for right in judges[left_index + 1 :]:
            common = sorted(set(by_judge_item[left]) & set(by_judge_item[right]))
            left_scores = [by_judge_item[left][item] for item in common]
            right_scores = [by_judge_item[right][item] for item in common]
            correlations.append(
                {
                    "left": left,
                    "right": right,
                    "n": len(common),
                    "spearman": spearman_rank_correlation(left_scores, right_scores),
                }
            )
            paired_rows = [
                {
                    "paper_id": next(
                        (
                            row.get("paper_id") or row["item_id"]
                            for row in valid
                            if row["item_id"] == item
                        ),
                        item,
                    ),
                    "shift": by_judge_item[left][item] - by_judge_item[right][item],
                }
                for item in common
            ]
            score_shifts.append(
                {
                    "left": left,
                    "right": right,
                    **clustered_bootstrap_ci(
                        paired_rows,
                        "shift",
                        iterations=iterations,
                        seed=seed,
                    ),
                }
            )

    rankings: dict[str, list[dict[str, Any]]] = {}
    for judge, systems in by_judge_system.items():
        rankings[judge] = sorted(
            (
                {
                    "system": system,
                    "mean_score": sum(scores) / len(scores),
                    "n": len(scores),
                }
                for system, scores in systems.items()
            ),
            key=lambda row: (-row["mean_score"], row["system"]),
        )
    ranking_orders = [
        tuple(row["system"] for row in rankings[judge]) for judge in sorted(rankings)
    ]
    top_systems = {order[0] for order in ranking_orders if order}

    pairwise_directions: dict[str, list[int]] = defaultdict(list)
    systems = sorted(
        {system for values in by_judge_system.values() for system in values}
    )
    for judge in judges:
        means = {
            system: sum(scores) / len(scores)
            for system, scores in by_judge_system[judge].items()
        }
        for index, left in enumerate(systems):
            for right in systems[index + 1 :]:
                if left not in means or right not in means:
                    continue
                delta = means[left] - means[right]
                pairwise_directions[f"{left}__vs__{right}"].append(
                    1 if delta > 0 else (-1 if delta < 0 else 0)
                )
    robustness = {
        pair: len(directions) == len(judges) and len(set(directions)) == 1
        for pair, directions in pairwise_directions.items()
    }
    return {
        "judge_count": len(judges),
        "item_count": len(item_labels),
        "per_item_exact_label_agreement": (
            sum(len(labels) == 1 for labels in item_labels.values()) / len(item_labels)
            if item_labels
            else None
        ),
        "rank_correlations": correlations,
        "score_shifts": score_shifts,
        "system_rankings": rankings,
        "top_system_stable": len(top_systems) <= 1 and bool(top_systems),
        "pairwise_direction_robust": robustness,
        "robustness_rule": "direction must be preserved across all three judges",
    }


def contamination_sensitivity_report(
    unmasked_rows: list[dict[str, Any]],
    masked_rows: list[dict[str, Any]],
    *,
    seed: int = 20260724,
    iterations: int = 2000,
) -> dict[str, Any]:
    """Compare masked and unmasked scores as a contamination sensitivity proxy."""
    unmasked = {
        (str(row.get("item_id")), str(row.get("judge"))): row
        for row in unmasked_rows
        if row.get("score") is not None
    }
    paired: list[dict[str, Any]] = []
    for row in masked_rows:
        key = (str(row.get("item_id")), str(row.get("judge")))
        baseline = unmasked.get(key)
        if baseline is None or row.get("score") is None:
            continue
        paired.append(
            {
                "paper_id": row.get("paper_id") or row.get("item_id"),
                "item_id": row.get("item_id"),
                "judge": row.get("judge"),
                "system": row.get("system"),
                "cohort": row.get("cohort") or "unknown",
                "score_shift": float(row["score"]) - float(baseline["score"]),
            }
        )
    by_cohort: dict[str, Any] = {}
    for cohort in sorted({row["cohort"] for row in paired}):
        rows = [row for row in paired if row["cohort"] == cohort]
        by_cohort[cohort] = clustered_bootstrap_ci(
            rows,
            "score_shift",
            iterations=iterations,
            seed=seed,
        )
    return {
        "interpretation": "contamination sensitivity proxy; model training data are not observable",
        "paired_item_judge_count": len(paired),
        "overall_score_shift": clustered_bootstrap_ci(
            paired,
            "score_shift",
            iterations=iterations,
            seed=seed,
        ),
        "score_shift_by_cohort": by_cohort,
    }


def write_judge_outputs(
    output_dir: Path, rows: list[dict[str, Any]], stats: dict[str, int]
) -> None:
    write_jsonl(output_dir / "judge_results.jsonl", rows)
    write_json(output_dir / "judge_run_stats.json", stats)
    write_json(output_dir / "judge_sensitivity.json", judge_sensitivity_report(rows))
