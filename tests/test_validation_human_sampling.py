from pathlib import Path

from validation.dataset import DatasetRequirements, preflight_dataset
from validation.human import (
    individual_human_observations,
    paper_level_human_means,
)
from validation.sampling import sample_audit_papers

FIXTURE = Path(__file__).parent / "fixtures" / "validation_dataset"


def test_human_aggregation_keeps_every_reviewer_before_paper_mean():
    records = [
        {
            "paper_id": "P1",
            "reviewers": [
                {"reviewer_id": "Human_1", "metrics": {"MCS": 0.2, "n_arcs": 2}},
                {"reviewer_id": "Human_2", "metrics": {"MCS": 0.8, "n_arcs": 3}},
            ],
        }
    ]

    observations = individual_human_observations(records, aspect="constructiveness")
    means = paper_level_human_means(observations)

    assert [row["reviewer_id"] for row in observations] == ["Human_1", "Human_2"]
    assert means[0]["human_reviewer_count"] == 2
    assert means[0]["MCS"] == 0.5


def test_depth_aggregation_does_not_select_only_first_human():
    records = [
        {
            "paper_id": "P1",
            "reviews_analysis": {
                "Human_1": [{"role": "Claim", "grounding_score": 0}],
                "Human_2": [{"role": "Premise", "grounding_score": 1}],
            },
        }
    ]

    observations = individual_human_observations(records, aspect="depth")

    assert len(observations) == 2
    assert {row["reviewer_id"] for row in observations} == {"Human_1", "Human_2"}


def test_audit_sampling_is_deterministic_and_stratified():
    requirements = DatasetRequirements(
        expected_total=2,
        expected_per_venue=1,
        required_venues=("ICLR2024", "ICML2025"),
        publication=False,
    )
    papers = preflight_dataset(FIXTURE, requirements).papers

    first, first_strata = sample_audit_papers(papers, per_venue=1, seed=20260724)
    second, second_strata = sample_audit_papers(papers, per_venue=1, seed=20260724)

    assert [paper.paper_id for paper in first] == [paper.paper_id for paper in second]
    assert first_strata == second_strata
    assert len(first) == 2
    assert {row["decision_stratum"] for row in first_strata} == {
        "accept",
        "venue_distribution",
    }
