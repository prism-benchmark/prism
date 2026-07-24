import json
from pathlib import Path

import pytest

from validation.annotations import (
    expert_grounded_metrics,
    export_annotation_bundles,
    import_annotations,
    validate_submission,
)
from validation.dataset import DatasetRequirements, preflight_dataset
from validation.io import read_json

FIXTURE = Path(__file__).parent / "fixtures" / "validation_dataset"


def _export(tmp_path):
    requirements = DatasetRequirements(
        expected_total=2,
        expected_per_venue=1,
        required_venues=("ICLR2024", "ICML2025"),
        publication=False,
    )
    papers = preflight_dataset(FIXTURE, requirements).papers
    output = tmp_path / "annotations"
    export_annotation_bundles(papers, output)
    return output


def _complete_submission(task, annotator_id):
    source_ids = [review["source_id"] for review in task["reviews"]]
    return {
        "schema_version": 1,
        "task_id": task["task_id"],
        "paper_id": task["paper_id"],
        "annotator_id": annotator_id,
        "expert_flaws": [
            {
                "flaw_id": "E1",
                "severity": "critical",
                "paper_evidence": [{"start": 0, "end": 5}],
            }
        ],
        "review_flaws": {
            source_id: [
                {
                    "finding_id": "F1",
                    "expert_flaw_id": "E1",
                    "severity": "critical",
                    "review_evidence": {"start": 0, "end": 5},
                }
            ]
            for source_id in source_ids
        },
        "novelty": {
            source_id: {
                "claims": [],
                "prior_work_labels": [],
                "verification": [{"claim_id": "C1", "label": "supported"}],
            }
            for source_id in source_ids
        },
        "review_ratings": {
            source_id: {
                "constructiveness": 3 + index % 2,
                "depth": 2 + (index % 2) * 3,
                "evidence": [{"start": 0, "end": 5}],
            }
            for index, source_id in enumerate(source_ids)
        },
    }


def test_export_is_blinded_and_mapping_is_separate(tmp_path):
    output = _export(tmp_path)
    task_path = next((output / "tasks").glob("*.json"))
    task_text = task_path.read_text(encoding="utf-8").lower()

    assert '"system"' not in task_text
    assert '"reviewer_id"' not in task_text
    assert (output / "admin" / "source_map.json").is_file()


def test_submission_contract_rejects_incomplete_unknown_and_leaked_labels(tmp_path):
    output = _export(tmp_path)
    task = read_json(next((output / "tasks").glob("*.json")))
    submission = _complete_submission(task, "expert-a")
    submission["paper_id"] = "unknown"
    submission["review_flaws"]["SEA"] = submission["review_flaws"].pop(
        next(iter(submission["review_flaws"]))
    )

    errors = validate_submission(submission, task)

    assert "unknown or mismatched paper_id" in errors
    assert any("source-name leakage" in error for error in errors)
    assert any("every opaque source" in error for error in errors)


def test_import_requires_two_independent_experts_and_emits_disagreements(tmp_path):
    output = _export(tmp_path)
    submissions = tmp_path / "submissions"
    submissions.mkdir()
    for task_path in sorted((output / "tasks").glob("*.json")):
        task = read_json(task_path)
        left = _complete_submission(task, "expert-a")
        right = _complete_submission(task, "expert-b")
        right["review_ratings"][next(iter(right["review_ratings"]))]["depth"] = 4
        (submissions / f"{task['task_id']}-a.json").write_text(
            json.dumps(left), encoding="utf-8"
        )
        (submissions / f"{task['task_id']}-b.json").write_text(
            json.dumps(right), encoding="utf-8"
        )

    result = import_annotations(output / "tasks", submissions, output / "import")

    assert result["submission_count"] == 4
    assert result["adjudication_task_count"] == 2
    assert (output / "import" / "adjudication_tasks.jsonl").is_file()


def test_import_rejects_duplicate_annotator_assignments(tmp_path):
    output = _export(tmp_path)
    task = read_json(next((output / "tasks").glob("*.json")))
    submission = _complete_submission(task, "expert-a")
    submissions = tmp_path / "submissions"
    submissions.mkdir()
    for index in (1, 2):
        (submissions / f"{index}.json").write_text(
            json.dumps(submission), encoding="utf-8"
        )

    with pytest.raises(ValueError, match="duplicate annotator assignment"):
        import_annotations(output / "tasks", submissions, output / "import")


def test_expert_grounded_precision_recall_f1_and_recall_at_k():
    inventory = [
        {"flaw_id": "E1", "severity": "critical"},
        {"flaw_id": "E2", "severity": "minor"},
    ]
    findings = [
        {"finding_id": "F1", "expert_flaw_id": "E1", "severity": "critical"},
        {"finding_id": "F2", "expert_flaw_id": None, "severity": "minor"},
    ]

    metrics = expert_grounded_metrics(inventory, findings)

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["recall_at_1"] == 0.5
    assert metrics["severity_accuracy"] == 1.0


def test_third_expert_adjudication_produces_grounded_metrics(tmp_path):
    output = _export(tmp_path)
    submissions = tmp_path / "submissions"
    submissions.mkdir()
    changed_paths = {}
    for task_path in sorted((output / "tasks").glob("*.json")):
        task = read_json(task_path)
        left = _complete_submission(task, "expert-a")
        right = _complete_submission(task, "expert-b")
        source_id = next(iter(right["review_ratings"]))
        right["review_ratings"][source_id]["depth"] = 4
        changed_paths[task["task_id"]] = (
            source_id,
            left["review_ratings"][source_id]["depth"],
        )
        for suffix, payload in (("a", left), ("b", right)):
            (submissions / f"{task['task_id']}-{suffix}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
    first_import = output / "first_import"
    import_annotations(output / "tasks", submissions, first_import)
    adjudication_tasks = [
        json.loads(line)
        for line in (first_import / "adjudication_tasks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    adjudications = tmp_path / "adjudications"
    adjudications.mkdir()
    for task in adjudication_tasks:
        source_id, value = changed_paths[task["task_id"]]
        payload = {
            "task_id": task["task_id"],
            "adjudicator_id": "expert-c",
            "resolutions": [
                {"path": item["path"], "value": value} for item in task["disagreements"]
            ],
        }
        (adjudications / f"{task['task_id']}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    result = import_annotations(
        output / "tasks",
        submissions,
        output / "final_import",
        adjudications,
    )

    assert result["adjudicated_paper_count"] == 2
    assert (output / "final_import" / "expert_grounded_metrics.jsonl").is_file()
    assert (output / "final_import" / "expert_grounded_intervals.jsonl").is_file()
