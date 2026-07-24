from __future__ import annotations

import copy
import random
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .constants import (
    DEFAULT_SEED,
    VALID_ORDINAL_RATINGS,
    VALID_SEVERITIES,
    VALID_SUPPORT_LABELS,
)
from .dataset import PaperRecord
from .io import read_json, read_jsonl, write_json, write_jsonl
from .reviews import load_review_observations
from .statistics import (
    clustered_bootstrap_ci,
    cohen_kappa,
    krippendorff_alpha,
    safe_ratio,
    span_f1,
    spearman_rank_correlation,
    weighted_kappa,
)

SYSTEM_NAMES = {
    "sea",
    "reviewer2",
    "reviewer 2",
    "treereview",
    "tree review",
    "deepreview",
    "deep review",
    "cyclereview",
    "cycle review",
}


def _opaque_ids(count: int) -> list[str]:
    return [f"S{index:02d}" for index in range(1, count + 1)]


def _annotation_template(task: dict[str, Any]) -> dict[str, Any]:
    source_ids = [source["source_id"] for source in task["reviews"]]
    return {
        "schema_version": 1,
        "task_id": task["task_id"],
        "paper_id": task["paper_id"],
        "annotator_id": "",
        "expert_flaws": [],
        "review_flaws": {source_id: [] for source_id in source_ids},
        "novelty": {
            source_id: {
                "claims": [],
                "prior_work_labels": [],
                "verification": [],
            }
            for source_id in source_ids
        },
        "review_ratings": {
            source_id: {
                "constructiveness": None,
                "depth": None,
                "evidence": [],
            }
            for source_id in source_ids
        },
    }


def export_annotation_bundles(
    papers: Iterable[PaperRecord],
    output_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    tasks_dir = output_dir / "tasks"
    templates_dir = output_dir / "submission_templates"
    admin_dir = output_dir / "admin"
    source_map: dict[str, Any] = {}
    task_index: list[dict[str, Any]] = []
    for paper in sorted(papers, key=lambda item: (item.venue_key, item.paper_id)):
        observations: list[dict[str, str]] = []
        for source, path in paper.review_paths.items():
            observations.extend(load_review_observations(path, source))
        rng = random.Random(f"{seed}:{paper.venue_key}:{paper.paper_id}")
        rng.shuffle(observations)
        opaque = _opaque_ids(len(observations))
        reviews: list[dict[str, str]] = []
        mapping: dict[str, dict[str, str]] = {}
        for source_id, observation in zip(opaque, observations):
            reviews.append({"source_id": source_id, "review_text": observation["text"]})
            mapping[source_id] = {
                "system": observation["source_id"],
                "reviewer_id": observation["reviewer_id"],
            }
        task = {
            "schema_version": 1,
            "task_id": f"{paper.venue_key}-{paper.paper_id}",
            "paper_id": paper.paper_id,
            "venue_year": paper.venue_key,
            "paper_text": paper.paper_path.read_text(encoding="utf-8"),
            "reviews": reviews,
            "instructions": {
                "expert_flaws": "Inventory flaws with critical/minor severity and paper evidence.",
                "review_flaws": "Extract each review finding in order and map it to one expert flaw or null.",
                "novelty": "Extract claims, label prior work relevance, and verify supported/partial/unsupported.",
                "review_ratings": "Rate constructiveness and depth from 1 to 5 with cited evidence.",
            },
        }
        write_json(tasks_dir / f"{task['task_id']}.json", task)
        write_json(
            templates_dir / f"{task['task_id']}.json", _annotation_template(task)
        )
        source_map[task["task_id"]] = mapping
        task_index.append(
            {
                "task_id": task["task_id"],
                "paper_id": paper.paper_id,
                "venue_year": paper.venue_key,
                "source_count": len(reviews),
            }
        )
    write_json(admin_dir / "source_map.json", source_map)
    write_jsonl(output_dir / "task_index.jsonl", task_index)
    return {
        "paper_count": len(task_index),
        "task_count": len(task_index),
        "review_count": sum(item["source_count"] for item in task_index),
    }


def _all_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _all_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_strings(item)


def _has_source_leakage(submission: dict[str, Any]) -> bool:
    forbidden_fields = {"system", "system_name", "reviewer_system", "model_name"}
    if any(field in submission for field in forbidden_fields):
        return True
    pattern = re.compile(
        r"\b("
        + "|".join(
            re.escape(name) for name in sorted(SYSTEM_NAMES, key=len, reverse=True)
        )
        + r")\b",
        re.IGNORECASE,
    )
    # Free-form evidence can quote paper language, so inspect only source-bearing
    # identifiers and explicit metadata fields rather than arbitrary prose.
    source_values: list[str] = []
    for key in ("source_id", "reviewer_id", "system", "system_name", "model_name"):
        if key in submission:
            source_values.extend(_all_strings(submission[key]))
    for field in ("review_flaws", "novelty", "review_ratings"):
        value = submission.get(field)
        if isinstance(value, dict):
            source_values.extend(str(key) for key in value)
    return any(pattern.search(value) for value in source_values)


def _valid_span(span: Any) -> bool:
    return (
        isinstance(span, dict)
        and isinstance(span.get("start"), int)
        and isinstance(span.get("end"), int)
        and 0 <= span["start"] < span["end"]
    )


def validate_submission(
    submission: dict[str, Any],
    task: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if submission.get("paper_id") != task.get("paper_id"):
        errors.append("unknown or mismatched paper_id")
    if submission.get("task_id") != task.get("task_id"):
        errors.append("unknown or mismatched task_id")
    if not str(submission.get("annotator_id") or "").strip():
        errors.append("annotator_id is required")
    if _has_source_leakage(submission):
        errors.append("source-name leakage detected")
    source_ids = {review["source_id"] for review in task.get("reviews", [])}
    flaws = submission.get("expert_flaws")
    if not isinstance(flaws, list):
        errors.append("expert_flaws must be a list")
        flaws = []
    flaw_ids: set[str] = set()
    for index, flaw in enumerate(flaws):
        if not isinstance(flaw, dict):
            errors.append(f"expert_flaws[{index}] must be an object")
            continue
        flaw_id = str(flaw.get("flaw_id") or "")
        if not flaw_id or flaw_id in flaw_ids:
            errors.append(f"expert_flaws[{index}] has a missing or duplicate flaw_id")
        flaw_ids.add(flaw_id)
        if str(flaw.get("severity") or "").lower() not in VALID_SEVERITIES:
            errors.append(f"expert_flaws[{index}] has invalid severity")
        evidence = flaw.get("paper_evidence")
        if (
            not isinstance(evidence, list)
            or not evidence
            or not all(_valid_span(span) for span in evidence)
        ):
            errors.append(f"expert_flaws[{index}] requires valid paper_evidence spans")

    review_flaws = submission.get("review_flaws")
    if not isinstance(review_flaws, dict) or set(review_flaws) != source_ids:
        errors.append("review_flaws must contain every opaque source exactly once")
    else:
        for source_id, findings in review_flaws.items():
            if not isinstance(findings, list):
                errors.append(f"review_flaws.{source_id} must be a list")
                continue
            finding_ids: set[str] = set()
            for finding in findings:
                finding_id = (
                    str(finding.get("finding_id") or "")
                    if isinstance(finding, dict)
                    else ""
                )
                if not finding_id or finding_id in finding_ids:
                    errors.append(
                        f"review_flaws.{source_id} has duplicate/missing finding_id"
                    )
                finding_ids.add(finding_id)
                mapped = (
                    finding.get("expert_flaw_id") if isinstance(finding, dict) else None
                )
                if mapped is not None and mapped not in flaw_ids:
                    errors.append(
                        f"review_flaws.{source_id} maps to unknown expert flaw"
                    )
                if not isinstance(finding, dict) or not _valid_span(
                    finding.get("review_evidence")
                ):
                    errors.append(f"review_flaws.{source_id} requires review_evidence")

    novelty = submission.get("novelty")
    if not isinstance(novelty, dict) or set(novelty) != source_ids:
        errors.append("novelty must contain every opaque source exactly once")
    else:
        for source_id, labels in novelty.items():
            if not isinstance(labels, dict):
                errors.append(f"novelty.{source_id} must be an object")
                continue
            for required in ("claims", "prior_work_labels", "verification"):
                if not isinstance(labels.get(required), list):
                    errors.append(f"novelty.{source_id}.{required} must be a list")
            for item in labels.get("verification") or []:
                if str(item.get("label") or "").lower() not in VALID_SUPPORT_LABELS:
                    errors.append(f"novelty.{source_id} has invalid verification label")

    ratings = submission.get("review_ratings")
    if not isinstance(ratings, dict) or set(ratings) != source_ids:
        errors.append("review_ratings must contain every opaque source exactly once")
    else:
        for source_id, rating in ratings.items():
            if not isinstance(rating, dict):
                errors.append(f"review_ratings.{source_id} must be an object")
                continue
            if rating.get("constructiveness") not in VALID_ORDINAL_RATINGS:
                errors.append(
                    f"review_ratings.{source_id} has invalid constructiveness"
                )
            if rating.get("depth") not in VALID_ORDINAL_RATINGS:
                errors.append(f"review_ratings.{source_id} has invalid depth")
            evidence = rating.get("evidence")
            if (
                not isinstance(evidence, list)
                or not evidence
                or not all(_valid_span(span) for span in evidence)
            ):
                errors.append(f"review_ratings.{source_id} requires cited evidence")
    return errors


def load_tasks(tasks_dir: Path) -> dict[str, dict[str, Any]]:
    tasks: dict[str, dict[str, Any]] = {}
    for path in sorted(tasks_dir.glob("*.json")):
        task = read_json(path)
        task_id = str(task.get("task_id") or "")
        if not task_id or task_id in tasks:
            raise ValueError(f"duplicate or missing task_id in {path}")
        tasks[task_id] = task
    return tasks


def load_submissions(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        return read_jsonl(path) if path.suffix == ".jsonl" else [read_json(path)]
    return [read_json(item) for item in sorted(path.glob("*.json"))]


def _differences(left: Any, right: Any, path: str = "$") -> list[dict[str, Any]]:
    if type(left) is not type(right):
        return [{"path": path, "left": left, "right": right}]
    if isinstance(left, dict):
        differences: list[dict[str, Any]] = []
        for key in sorted(set(left) | set(right)):
            if key == "annotator_id":
                continue
            if key not in left or key not in right:
                differences.append(
                    {
                        "path": f"{path}.{key}",
                        "left": left.get(key),
                        "right": right.get(key),
                    }
                )
            else:
                differences.extend(_differences(left[key], right[key], f"{path}.{key}"))
        return differences
    if isinstance(left, list):
        if left == right:
            return []
        return [{"path": path, "left": left, "right": right}]
    return [] if left == right else [{"path": path, "left": left, "right": right}]


def import_annotations(
    tasks_dir: Path,
    submissions_path: Path,
    output_dir: Path,
    adjudications_path: Path | None = None,
) -> dict[str, Any]:
    tasks = load_tasks(tasks_dir)
    submissions = load_submissions(submissions_path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_errors: list[str] = []
    assignments: set[tuple[str, str]] = set()
    for index, submission in enumerate(submissions):
        task_id = str(submission.get("task_id") or "")
        task = tasks.get(task_id)
        if task is None:
            all_errors.append(f"submission {index}: unknown task_id {task_id!r}")
            continue
        annotator_id = str(submission.get("annotator_id") or "")
        assignment = (task_id, annotator_id)
        if assignment in assignments:
            all_errors.append(
                f"{task_id}: duplicate annotator assignment {annotator_id!r}"
            )
        assignments.add(assignment)
        errors = validate_submission(submission, task)
        all_errors.extend(f"{task_id}/{annotator_id}: {error}" for error in errors)
        grouped[task_id].append(submission)
    for task_id in tasks:
        assigned = grouped.get(task_id, [])
        if len(assigned) != 2:
            all_errors.append(
                f"{task_id}: requires exactly two independent submissions, found {len(assigned)}"
            )
        elif assigned[0].get("annotator_id") == assigned[1].get("annotator_id"):
            all_errors.append(f"{task_id}: annotators must be independent")
    if all_errors:
        write_json(output_dir / "import_errors.json", {"errors": all_errors})
        raise ValueError(
            "annotation import rejected:\n  - " + "\n  - ".join(all_errors)
        )

    adjudication_tasks: list[dict[str, Any]] = []
    agreement_rows: list[dict[str, Any]] = []
    for task_id, pair in sorted(grouped.items()):
        differences = _differences(pair[0], pair[1])
        if differences:
            adjudication_tasks.append(
                {
                    "task_id": task_id,
                    "paper_id": tasks[task_id]["paper_id"],
                    "annotators": [pair[0]["annotator_id"], pair[1]["annotator_id"]],
                    "disagreements": differences,
                    "adjudicator_id": "",
                    "resolutions": [],
                }
            )
        for source_id in pair[0]["review_ratings"]:
            agreement_rows.append(
                {
                    "task_id": task_id,
                    "source_id": source_id,
                    "constructiveness_left": pair[0]["review_ratings"][source_id][
                        "constructiveness"
                    ],
                    "constructiveness_right": pair[1]["review_ratings"][source_id][
                        "constructiveness"
                    ],
                    "depth_left": pair[0]["review_ratings"][source_id]["depth"],
                    "depth_right": pair[1]["review_ratings"][source_id]["depth"],
                }
            )
    write_jsonl(output_dir / "validated_submissions.jsonl", submissions)
    write_jsonl(output_dir / "adjudication_tasks.jsonl", adjudication_tasks)
    agreement = {
        "constructiveness_weighted_kappa": weighted_kappa(
            [row["constructiveness_left"] for row in agreement_rows],
            [row["constructiveness_right"] for row in agreement_rows],
        ),
        "depth_weighted_kappa": weighted_kappa(
            [row["depth_left"] for row in agreement_rows],
            [row["depth_right"] for row in agreement_rows],
        ),
        "binary_flaw_presence_kappa": _binary_flaw_presence_kappa(grouped),
        "evidence_span_f1": _evidence_agreement(grouped),
    }
    finalized: list[dict[str, Any]] = []
    if adjudications_path is not None or not adjudication_tasks:
        if adjudications_path is not None:
            finalized = _apply_adjudications(
                grouped,
                adjudication_tasks,
                load_submissions(adjudications_path),
            )
        else:
            finalized = [copy.deepcopy(pair[0]) for _, pair in sorted(grouped.items())]
        write_jsonl(output_dir / "adjudicated_submissions.jsonl", finalized)
        agreement["constructiveness_krippendorff_alpha"] = _rating_alpha(
            grouped, finalized, "constructiveness"
        )
        agreement["depth_krippendorff_alpha"] = _rating_alpha(
            grouped, finalized, "depth"
        )
        source_map_path = tasks_dir.parent / "admin" / "source_map.json"
        source_map = read_json(source_map_path) if source_map_path.is_file() else {}
        metrics, intervals, rank_correlations = _adjudicated_metrics(
            finalized, source_map
        )
        write_jsonl(output_dir / "expert_grounded_metrics.jsonl", metrics)
        write_jsonl(output_dir / "expert_grounded_intervals.jsonl", intervals)
        write_json(output_dir / "expert_rank_correlations.json", rank_correlations)
    write_json(output_dir / "agreement.json", agreement)
    return {
        "submission_count": len(submissions),
        "paper_count": len(grouped),
        "adjudication_task_count": len(adjudication_tasks),
        "adjudicated_paper_count": len(finalized),
        "agreement": agreement,
    }


def _binary_flaw_presence_kappa(
    grouped: dict[str, list[dict[str, Any]]],
) -> float | None:
    left: list[int] = []
    right: list[int] = []
    for pair in grouped.values():
        sources = sorted(pair[0]["review_flaws"])
        for source_id in sources:
            left.append(int(bool(pair[0]["review_flaws"][source_id])))
            right.append(int(bool(pair[1]["review_flaws"][source_id])))
    return cohen_kappa(left, right)


def _evidence_agreement(grouped: dict[str, list[dict[str, Any]]]) -> float | None:
    scores: list[float] = []
    for pair in grouped.values():
        left_spans = [
            (span["start"], span["end"])
            for flaw in pair[0]["expert_flaws"]
            for span in flaw["paper_evidence"]
        ]
        right_spans = [
            (span["start"], span["end"])
            for flaw in pair[1]["expert_flaws"]
            for span in flaw["paper_evidence"]
        ]
        value = span_f1(left_spans, right_spans)["f1"]
        if value is not None:
            scores.append(value)
    return sum(scores) / len(scores) if scores else None


def _set_resolution(target: dict[str, Any], path: str, value: Any) -> None:
    if not path.startswith("$."):
        raise ValueError(f"invalid adjudication path: {path}")
    parts = path[2:].split(".")
    cursor: Any = target
    for part in parts[:-1]:
        if not isinstance(cursor, dict) or part not in cursor:
            raise ValueError(f"unknown adjudication path: {path}")
        cursor = cursor[part]
    if not isinstance(cursor, dict) or parts[-1] not in cursor:
        raise ValueError(f"unknown adjudication path: {path}")
    cursor[parts[-1]] = value


def _apply_adjudications(
    grouped: dict[str, list[dict[str, Any]]],
    tasks: list[dict[str, Any]],
    adjudications: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    expected = {task["task_id"]: task for task in tasks}
    provided: dict[str, dict[str, Any]] = {}
    for adjudication in adjudications:
        task_id = str(adjudication.get("task_id") or "")
        if task_id in provided:
            raise ValueError(f"duplicate adjudication for {task_id}")
        if task_id not in expected:
            raise ValueError(f"unknown adjudication task {task_id!r}")
        provided[task_id] = adjudication
    if set(provided) != set(expected):
        missing = sorted(set(expected) - set(provided))
        raise ValueError(f"missing adjudications for: {', '.join(missing)}")
    finalized: list[dict[str, Any]] = []
    for task_id, pair in sorted(grouped.items()):
        if task_id not in expected:
            finalized.append(copy.deepcopy(pair[0]))
            continue
        adjudication = provided[task_id]
        adjudicator = str(adjudication.get("adjudicator_id") or "").strip()
        if not adjudicator or adjudicator in {
            str(pair[0]["annotator_id"]),
            str(pair[1]["annotator_id"]),
        }:
            raise ValueError(
                f"{task_id}: adjudicator must be an independent third expert"
            )
        resolutions = adjudication.get("resolutions")
        if not isinstance(resolutions, list):
            raise TypeError(f"{task_id}: resolutions must be a list")
        expected_paths = {item["path"] for item in expected[task_id]["disagreements"]}
        resolved_paths = {
            str(item.get("path") or "")
            for item in resolutions
            if isinstance(item, dict)
        }
        if resolved_paths != expected_paths:
            raise ValueError(
                f"{task_id}: every disagreement must be resolved exactly once"
            )
        final = copy.deepcopy(pair[0])
        final["annotator_id"] = adjudicator
        final["adjudicated_from"] = [
            pair[0]["annotator_id"],
            pair[1]["annotator_id"],
        ]
        for resolution in resolutions:
            _set_resolution(final, resolution["path"], resolution.get("value"))
        finalized.append(final)
    return finalized


def _rating_alpha(
    grouped: dict[str, list[dict[str, Any]]],
    finalized: list[dict[str, Any]],
    metric: str,
) -> float | None:
    final_by_task = {item["task_id"]: item for item in finalized}
    ratings: list[list[int]] = []
    for task_id, pair in grouped.items():
        final = final_by_task.get(task_id)
        for source_id in pair[0]["review_ratings"]:
            unit = [
                pair[0]["review_ratings"][source_id][metric],
                pair[1]["review_ratings"][source_id][metric],
            ]
            if final:
                unit.append(final["review_ratings"][source_id][metric])
            ratings.append(unit)
    return krippendorff_alpha(ratings, ordinal=True)


def _adjudicated_metrics(
    finalized: list[dict[str, Any]],
    source_map: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rating_by_system: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for submission in finalized:
        task_id = submission["task_id"]
        mapping = source_map.get(task_id) or {}
        for source_id, findings in submission["review_flaws"].items():
            system = (mapping.get(source_id) or {}).get("system") or source_id
            metrics = expert_grounded_metrics(submission["expert_flaws"], findings)
            row = {
                "task_id": task_id,
                "paper_id": submission["paper_id"],
                "source_id": source_id,
                "system": system,
                **metrics,
            }
            rows.append(row)
            ratings = submission["review_ratings"][source_id]
            rating_by_system[system]["constructiveness"].append(
                float(ratings["constructiveness"])
            )
            rating_by_system[system]["depth"].append(float(ratings["depth"]))
    intervals: list[dict[str, Any]] = []
    for system in sorted({row["system"] for row in rows}):
        system_rows = [row for row in rows if row["system"] == system]
        for metric in (
            "precision",
            "recall",
            "f1",
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "severity_accuracy",
        ):
            intervals.append(
                {
                    "system": system,
                    "metric": metric,
                    **clustered_bootstrap_ci(system_rows, metric),
                }
            )
    systems = sorted(rating_by_system)
    rank_correlations: dict[str, Any] = {}
    for metric in ("constructiveness", "depth"):
        means = [
            sum(rating_by_system[system][metric])
            / len(rating_by_system[system][metric])
            for system in systems
        ]
        # The two construct ratings are expert judgment axes; their system
        # ranking correlation is reported instead of treating either as model truth.
        other = "depth" if metric == "constructiveness" else "constructiveness"
        other_means = [
            sum(rating_by_system[system][other]) / len(rating_by_system[system][other])
            for system in systems
        ]
        rank_correlations[f"{metric}_vs_{other}"] = spearman_rank_correlation(
            means, other_means
        )
    return rows, intervals, rank_correlations


def expert_grounded_metrics(
    expert_flaws: list[dict[str, Any]],
    review_findings: list[dict[str, Any]],
    *,
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    expert_ids = {str(flaw["flaw_id"]) for flaw in expert_flaws}
    severity = {
        str(flaw["flaw_id"]): str(flaw["severity"]).lower() for flaw in expert_flaws
    }
    mapped = [
        finding
        for finding in review_findings
        if finding.get("expert_flaw_id") in expert_ids
    ]
    found_ids = {str(finding["expert_flaw_id"]) for finding in mapped}
    precision = safe_ratio(len(mapped), len(review_findings))
    recall = safe_ratio(len(found_ids), len(expert_ids))
    f1 = (
        safe_ratio(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )
    severity_labels = [
        int(
            str(finding.get("severity") or "").lower()
            == severity[finding["expert_flaw_id"]]
        )
        for finding in mapped
        if finding.get("severity") is not None
    ]
    result: dict[str, Any] = {
        "expert_count": len(expert_ids),
        "finding_count": len(review_findings),
        "matched_count": len(mapped),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "severity_accuracy": safe_ratio(sum(severity_labels), len(severity_labels)),
    }
    for k in k_values:
        top_ids = {
            str(finding["expert_flaw_id"])
            for finding in review_findings[:k]
            if finding.get("expert_flaw_id") in expert_ids
        }
        result[f"recall_at_{k}"] = safe_ratio(len(top_ids), len(expert_ids))
    return result
