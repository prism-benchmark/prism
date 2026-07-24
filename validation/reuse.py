from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dataset import find_exact_review_path
from .flaws import leave_one_reviewer_out_metrics, median_human_flaw_count
from .human import (
    human_metric_intervals,
    individual_human_observations,
    paper_level_human_means,
)
from .io import read_jsonl, write_json, write_jsonl
from .reviews import load_review_observations


def _venue_from_path(path: Path) -> str | None:
    lowered = path.as_posix().lower().replace("_", "")
    for venue in ("ICLR2024", "ICLR2025", "ICLR2026", "ICML2025", "NeurIPS2025"):
        if venue.lower() in lowered:
            return venue
    return None


def _safe_read_records(path: Path) -> list[dict[str, Any]]:
    try:
        if path.suffix == ".jsonl":
            return read_jsonl(path, strict=False)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        return [payload] if isinstance(payload, dict) else []
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return []


def _raw_flaw_list(record: dict[str, Any]) -> list[dict[str, Any]]:
    payload = record.get("micro_flaws_json") or record.get("micro_flaws")
    if isinstance(payload, dict):
        payload = payload.get("micro_flaws")
    return payload if isinstance(payload, list) else []


def _llm_source_from_path(path: Path) -> str | None:
    lowered = path.as_posix().lower()
    for source in ("cyclereview", "deepreview", "reviewer2", "tree", "sea"):
        if source in lowered:
            return source
    return None


def _review_texts(
    data_root: Path | None,
    venue: str | None,
    paper_id: str | None,
    result_path: Path,
) -> dict[str, str]:
    if data_root is None or venue is None or paper_id is None:
        return {}
    venue_root = data_root / venue
    result: dict[str, str] = {}
    human_path, _ = find_exact_review_path(venue_root / "human_reviews", paper_id)
    if human_path:
        for observation in load_review_observations(human_path, "human_reviews"):
            result[observation["reviewer_id"].lower()] = observation["text"]
    llm_source = _llm_source_from_path(result_path)
    if llm_source:
        llm_path, _ = find_exact_review_path(venue_root / llm_source, paper_id)
        if llm_path:
            observations = load_review_observations(llm_path, llm_source)
            if observations:
                result["llm_reviewer"] = observations[0]["text"]
    return result


def _novelty_records(cached_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for task3 in sorted(cached_root.rglob("task3_result.json")):
        task_dir = task3.parent
        task1 = task_dir / "task1_result.json"
        task2 = task_dir / "task2_result.json"
        if not task1.is_file() or not task2.is_file():
            continue
        parts = task_dir.parts
        records.append(
            {
                "paper_id": task_dir.name,
                "review_type": parts[-3] if len(parts) >= 3 else None,
                "conference": parts[-2] if len(parts) >= 2 else None,
                "task1": json.loads(task1.read_text(encoding="utf-8")),
                "task2": json.loads(task2.read_text(encoding="utf-8")),
                "task3": json.loads(task3.read_text(encoding="utf-8")),
                "source_paths": [str(task1), str(task2), str(task3)],
            }
        )
    return records


def reuse_cached_results(
    cached_root: Path,
    output_dir: Path,
    *,
    data_root: Path | None = None,
    bootstrap_iterations: int = 2000,
    seed: int = 20260724,
) -> dict[str, Any]:
    """Normalize existing artifacts without mutating or recomputing them."""
    cached_root = cached_root.resolve()
    output_dir = output_dir.resolve()
    constructiveness: list[dict[str, Any]] = []
    depth: list[dict[str, Any]] = []
    flaw_rows: list[dict[str, Any]] = []
    files_scanned = 0
    for path in sorted(cached_root.rglob("*")):
        if not path.is_file() or path.suffix not in {".json", ".jsonl"}:
            continue
        if output_dir in path.parents or "validation" in path.parts:
            continue
        files_scanned += 1
        records = _safe_read_records(path)
        if not records:
            continue
        venue = _venue_from_path(path)
        first = records[0]
        if "reviews_analysis" in first or (
            isinstance(first.get("reviewers"), dict)
            and any(str(key).lower().startswith("human") for key in first["reviewers"])
        ):
            depth.extend(
                individual_human_observations(records, aspect="depth", venue_key=venue)
            )
        if isinstance(first.get("reviewers"), list) and any(
            isinstance(review, dict) and isinstance(review.get("metrics"), dict)
            for review in first.get("reviewers") or []
        ):
            constructiveness.extend(
                individual_human_observations(
                    records, aspect="constructiveness", venue_key=venue
                )
            )
        for record in records:
            if "micro_flaws" not in record and "micro_flaws_json" not in record:
                continue
            raw_flaws = _raw_flaw_list(record)
            sources = sorted(
                {
                    source
                    for flaw in raw_flaws
                    for source, quote in (flaw.get("raw_arguments") or {}).items()
                    if isinstance(quote, str) and quote.strip()
                }
            )
            budget = median_human_flaw_count(record)
            review_texts = _review_texts(
                data_root.resolve() if data_root else None,
                venue,
                str(record.get("paper_id")) if record.get("paper_id") else None,
                path,
            )
            for source in sources:
                row = leave_one_reviewer_out_metrics(
                    record,
                    source,
                    review_text=(
                        (record.get("review_texts") or {}).get(source)
                        or review_texts.get(source.lower())
                    ),
                    matched_budget=budget,
                )
                row.update(
                    {
                        "paper_id": record.get("paper_id"),
                        "venue_key": venue,
                        "source_file": str(path),
                    }
                )
                flaw_rows.append(row)

    human_observations = constructiveness + depth
    human_means = paper_level_human_means(human_observations)
    interval_rows: list[dict[str, Any]] = []
    for aspect_rows in (constructiveness, depth):
        interval_rows.extend(
            human_metric_intervals(
                aspect_rows,
                iterations=bootstrap_iterations,
                seed=seed,
            )
        )
    novelty = _novelty_records(cached_root)
    normalized = output_dir / "cached"
    write_jsonl(normalized / "human_reviewer_observations.jsonl", human_observations)
    write_jsonl(normalized / "human_paper_means.jsonl", human_means)
    write_jsonl(normalized / "human_clustered_intervals.jsonl", interval_rows)
    write_jsonl(normalized / "flaw_leave_one_out.jsonl", flaw_rows)
    write_jsonl(normalized / "novelty_normalized.jsonl", novelty)
    summary = {
        "files_scanned": files_scanned,
        "human_reviewer_observations": len(human_observations),
        "human_paper_means": len(human_means),
        "flaw_metric_rows": len(flaw_rows),
        "novelty_complete_records": len(novelty),
        "accept_reject_scope": "ICLR 2024-2026 only",
        "source_root": str(cached_root),
    }
    write_json(normalized / "summary.json", summary)
    return summary
