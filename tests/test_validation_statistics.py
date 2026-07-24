import pytest

from validation.statistics import (
    clustered_bootstrap_ci,
    cohen_kappa,
    holm_correction,
    krippendorff_alpha,
    paired_clustered_bootstrap_ci,
    paired_system_comparisons,
    restrict_accept_reject_rows,
    span_f1,
    weighted_kappa,
)


def test_clustered_bootstrap_resamples_papers_not_individual_rows():
    rows = [
        {"paper_id": "A", "value": 0.0},
        {"paper_id": "A", "value": 0.0},
        {"paper_id": "B", "value": 1.0},
    ]

    first = clustered_bootstrap_ci(rows, "value", iterations=200, seed=7)
    second = clustered_bootstrap_ci(rows, "value", iterations=200, seed=7)

    assert first == second
    assert first["n_clusters"] == 2
    assert first["n_observations"] == 3
    assert first["estimate"] == pytest.approx(1 / 3)


def test_paired_bootstrap_and_holm_correction():
    rows = [
        {"paper_id": "A", "left": 2, "right": 1},
        {"paper_id": "B", "left": 4, "right": 2},
    ]

    interval = paired_clustered_bootstrap_ci(
        rows, "left", "right", iterations=100, seed=1
    )
    corrected = holm_correction({"a": 0.01, "b": 0.04, "missing": None})

    assert interval["estimate"] == 1.5
    assert corrected == {"a": 0.02, "b": 0.04, "missing": None}


def test_agreement_metrics_and_span_f1():
    assert cohen_kappa([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert weighted_kappa([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert krippendorff_alpha([[1, 1, 1], [2, 2, 2]], ordinal=True) == 1.0

    score = span_f1([(0, 4)], [(2, 6)])

    assert score["precision"] == 0.5
    assert score["recall"] == 0.5
    assert score["f1"] == 0.5


def test_paired_system_comparisons_are_corrected_and_decision_scope_is_iclr_only():
    rows = [
        {"paper_id": "A", "venue_key": "ICLR2024", "system": "human", "score": 0.2},
        {"paper_id": "A", "venue_key": "ICLR2024", "system": "sea", "score": 0.6},
        {"paper_id": "B", "venue_key": "ICML2025", "system": "human", "score": 0.2},
        {"paper_id": "B", "venue_key": "ICML2025", "system": "sea", "score": 0.8},
    ]

    scoped = restrict_accept_reject_rows(rows)
    comparisons = paired_system_comparisons(
        rows, metric="score", iterations=100, seed=4
    )

    assert {row["paper_id"] for row in scoped} == {"A"}
    assert comparisons[0]["estimate"] == pytest.approx(0.5)
    assert comparisons[0]["p_value_holm"] is not None
