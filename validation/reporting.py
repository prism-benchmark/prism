from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io import read_json, read_jsonl, write_csv, write_json


def capability_matrix(llm_config: dict[str, Any]) -> list[dict[str, Any]]:
    reviewers = llm_config.get("reviewers") or {}
    labels = {
        "sea": "SEA",
        "reviewer2": "Reviewer2",
        "treereview": "TreeReview",
        "deepreview": "DeepReview",
        "cyclereview": "CycleReview",
    }
    rows: list[dict[str, Any]] = []
    for key, label in labels.items():
        config = reviewers.get(key) or {}
        api_based = config.get("type") == "api"
        rows.append(
            {
                "system": label,
                "configured_type": config.get("type"),
                "original_model": config.get("model")
                or config.get("model_path")
                or config.get("model_size"),
                "supports_common_azure_openai_backend": api_based,
                "common_backbone_status": (
                    "eligible"
                    if api_based
                    else "unsupported; retain original system result"
                ),
                "comparison_level": (
                    "architecture-capable rerun"
                    if api_based
                    else "system-level comparison only"
                ),
            }
        )
    return rows


def _flatten(prefix: str, value: Any, result: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, result)
    elif isinstance(value, list):
        result[prefix] = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:
        result[prefix] = value


def _latex_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in text)


def write_latex_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("% No validation rows available.\n", encoding="utf-8")
        return
    columns = list(rows[0])
    lines = [
        r"\begin{tabular}{" + "l" * len(columns) + "}",
        r"\hline",
        " & ".join(_latex_escape(column) for column in columns) + r" \\",
        r"\hline",
    ]
    lines.extend(
        " & ".join(_latex_escape(row.get(column)) for column in columns) + r" \\"
        for row in rows
    )
    lines.extend([r"\hline", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _artifact_status(run_dir: Path) -> list[dict[str, Any]]:
    definitions = [
        ("cached_outputs", run_dir / "cached" / "summary.json", "cached"),
        (
            "judge_inference",
            run_dir / "judges" / "unmasked" / "judge_results.jsonl",
            "new_judge_inference",
        ),
        (
            "fulltext_retrieval",
            run_dir / "novelty_fulltext" / "results.jsonl",
            "full_text_retrieval",
        ),
        (
            "expert_annotations",
            run_dir / "annotations" / "import" / "validated_submissions.jsonl",
            "expert_annotation",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, path, category in definitions:
        count = 0
        if path.is_file():
            count = (
                len(read_jsonl(path, strict=False)) if path.suffix == ".jsonl" else 1
            )
        rows.append(
            {
                "artifact": name,
                "category": category,
                "status": "available" if path.is_file() else "awaiting",
                "record_count": count,
                "path": str(path.relative_to(run_dir)),
            }
        )
    return rows


def generate_report(
    run_dir: Path,
    *,
    llm_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    artifact_rows = _artifact_status(run_dir)
    matrix = capability_matrix(llm_config or {})
    summary_rows = artifact_rows + [
        {
            "artifact": f"backbone:{row['system']}",
            "category": "backbone_confounding",
            "status": row["common_backbone_status"],
            "record_count": "",
            "path": "",
        }
        for row in matrix
    ]
    report_dir = run_dir / "report"
    write_csv(report_dir / "validation_summary.csv", summary_rows)
    write_latex_table(report_dir / "validation_summary.tex", summary_rows)
    write_csv(report_dir / "capability_matrix.csv", matrix)
    write_latex_table(report_dir / "capability_matrix.tex", matrix)

    manifest_path = run_dir / "run_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    preflight_path = run_dir / "preflight.json"
    preflight = read_json(preflight_path) if preflight_path.is_file() else {}
    gates = {
        "dataset_complete": bool(preflight.get("ok")),
        "publication_profile": bool(preflight.get("publication_ready")),
        "cached_reanalysis_complete": bool(
            (manifest.get("gates") or {}).get("cached_reanalysis_complete")
        ),
        "audit_sample_complete": bool(
            (manifest.get("gates") or {}).get("audit_sample_complete")
        ),
        "judge_pilot_passed": bool(
            (manifest.get("gates") or {}).get("judge_pilot_passed")
        ),
        "judge_full_run_passed": bool(
            (manifest.get("gates") or {}).get("judge_full_run_passed")
        ),
        "novelty_fulltext_run_complete": bool(
            (manifest.get("gates") or {}).get("novelty_fulltext_run_complete")
        ),
        "annotation_rubric_clear": (manifest.get("gates") or {}).get(
            "annotation_rubric_clear"
        ),
        "expert_adjudication_complete": bool(
            (manifest.get("gates") or {}).get("expert_adjudication_complete")
        ),
    }
    all_passed = all(value is True for value in gates.values())
    report = {
        "run_id": run_dir.name,
        "gates": gates,
        "paper_update_allowed": all_passed,
        "paper_update_status": (
            "validation gates passed"
            if all_passed
            else "deferred until validation gates pass"
        ),
        "artifact_categories": artifact_rows,
        "accept_reject_scope": "ICLR 2024-2026 only",
        "novelty_term": "novelty-evidence alignment for abstract-only evidence",
        "fulltext_disclosure_required": True,
        "unsupported_shared_backbones_disclosed": True,
    }
    write_json(report_dir / "report.json", report)
    return report
