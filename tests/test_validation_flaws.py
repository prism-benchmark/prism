import json
from pathlib import Path

import pytest

from validation.flaws import (
    leave_one_reviewer_out_metrics,
    median_human_flaw_count,
    normalize_source_id,
)

FIXTURE = Path(__file__).parent / "fixtures" / "flaw_record.json"


def load_record():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_leave_one_out_reweights_consensus_and_marks_unique_valid_findings():
    review = (
        "The baseline coverage is narrow. "
        "The theorem needs a boundedness assumption. "
        "A target-only but valid observation."
    )
    result = leave_one_reviewer_out_metrics(
        load_record(), "LLM_Reviewer", review_text=review
    )

    assert result["critical_recall"] == 1.0
    assert result["minor_recall"] == 1.0
    assert result["critical_consensus_weighted_recall"] == 1.0
    assert result["minor_consensus_weighted_recall"] == 1.0
    assert result["reference_agreement_precision"] == pytest.approx(2 / 3)
    assert result["reference_agreement_f1"] == pytest.approx(0.8)
    assert result["recall_at_1"] == 0.5
    assert result["ordered_flaw_ids"] == ["F2", "F1", "F3"]
    assert result["unique_valid_findings"] == ["F3"]
    assert result["precision_interpretation"] == "reference_agreement"


def test_undefined_denominators_are_null():
    record = {
        "micro_flaws": [
            {"flaw_id": "M1", "raw_arguments": {"Human_1": "minor", "Human_2": "minor"}}
        ],
        "evaluations": {"M1": {"is_valid": True, "severity": "Minor"}},
    }

    result = leave_one_reviewer_out_metrics(record, "Human_1")

    assert result["critical_recall"] is None
    assert result["critical_consensus_weighted_recall"] is None


def test_human_source_matching_is_exact_and_budget_is_median():
    record = load_record()

    assert normalize_source_id("Human_1") != normalize_source_id("Human_10")
    assert median_human_flaw_count(record) == 2


def test_matched_budget_uses_ordered_findings():
    result = leave_one_reviewer_out_metrics(
        load_record(),
        "LLM_Reviewer",
        review_text="The baseline coverage is narrow. The theorem needs a boundedness assumption.",
        matched_budget=1,
    )

    assert result["matched_budget"] == 1
    assert result["matched_budget_recall"] == 0.5


def test_cached_pipeline_nested_flaw_schema_is_supported():
    fixture = load_record()
    record = {
        "paper_id": fixture["paper_id"],
        "micro_flaws": {"micro_flaws": fixture["micro_flaws"]},
        "evaluations": {"evaluations": fixture["evaluations"]},
    }

    result = leave_one_reviewer_out_metrics(record, "LLM_Reviewer")

    assert result["reference_count"] == 2
    assert result["detected_count"] == 3
