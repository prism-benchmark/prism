import json
from pathlib import Path

import run_validation
from validation.io import read_json

FIXTURES = Path(__file__).parent / "fixtures"
DATASET = FIXTURES / "validation_dataset"


def _command(output_root, *arguments):
    return run_validation.main(
        [
            *arguments,
            "--run-id",
            "fixture-run",
            "--output-root",
            str(output_root),
        ]
    )


def _completed_submission(task, annotator):
    source_ids = [review["source_id"] for review in task["reviews"]]
    return {
        "schema_version": 1,
        "task_id": task["task_id"],
        "paper_id": task["paper_id"],
        "annotator_id": annotator,
        "expert_flaws": [
            {
                "flaw_id": "E1",
                "severity": "minor",
                "paper_evidence": [{"start": 0, "end": 4}],
            }
        ],
        "review_flaws": {
            source_id: [
                {
                    "finding_id": "F1",
                    "expert_flaw_id": "E1",
                    "severity": "minor",
                    "review_evidence": {"start": 0, "end": 4},
                }
            ]
            for source_id in source_ids
        },
        "novelty": {
            source_id: {
                "claims": [],
                "prior_work_labels": [],
                "verification": [{"claim_id": "C1", "label": "partial"}],
            }
            for source_id in source_ids
        },
        "review_ratings": {
            source_id: {
                "constructiveness": 2 + index % 3,
                "depth": 3 + index % 2,
                "evidence": [{"start": 0, "end": 4}],
            }
            for index, source_id in enumerate(source_ids)
        },
    }


def test_offline_end_to_end_fixture(tmp_path):
    output_root = tmp_path / "output"
    common_data = (
        "--data-root",
        str(DATASET),
        "--fixture-profile",
        "--fixture-total",
        "2",
        "--fixture-per-venue",
        "1",
    )

    assert _command(output_root, "preflight", *common_data) == 0
    assert _command(output_root, "export-annotations", *common_data) == 0
    assert (
        _command(
            output_root,
            "reuse-results",
            "--cached-root",
            str(tmp_path / "empty-cache"),
            "--bootstrap-iterations",
            "20",
        )
        == 0
    )

    run_dir = output_root / "fixture-run"
    submissions = tmp_path / "submissions"
    submissions.mkdir()
    for task_path in sorted((run_dir / "annotations" / "tasks").glob("*.json")):
        task = read_json(task_path)
        for annotator in ("expert-a", "expert-b"):
            submission = _completed_submission(task, annotator)
            (submissions / f"{task['task_id']}-{annotator}.json").write_text(
                json.dumps(submission), encoding="utf-8"
            )
    assert (
        _command(
            output_root,
            "import-annotations",
            "--submissions",
            str(submissions),
        )
        == 0
    )

    assert (
        _command(
            output_root,
            "run-judges",
            "--inputs",
            str(FIXTURES / "judge_inputs.jsonl"),
            "--phase",
            "pilot",
            "--mock",
            "--bootstrap-iterations",
            "20",
        )
        == 0
    )
    assert (
        _command(
            output_root,
            "run-novelty-fulltext",
            "--inputs",
            str(FIXTURES / "novelty_candidates.jsonl"),
            "--offline",
            "--mock",
        )
        == 0
    )
    assert _command(output_root, "report") == 0

    manifest = read_json(run_dir / "run_manifest.json")
    report = read_json(run_dir / "report" / "report.json")
    assert manifest["gates"]["judge_mock_passed"] is True
    assert manifest["gates"].get("judge_pilot_passed") is not True
    assert manifest["gates"]["annotation_rubric_clear"] is True
    assert report["paper_update_allowed"] is False
    assert (run_dir / "report" / "validation_summary.csv").is_file()
    assert (run_dir / "report" / "validation_summary.tex").is_file()
