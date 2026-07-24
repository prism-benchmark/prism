import json
import shutil
from pathlib import Path

from validation.dataset import (
    DatasetRequirements,
    find_exact_review_path,
    preflight_dataset,
)

FIXTURE = Path(__file__).parent / "fixtures" / "validation_dataset"
REQUIREMENTS = DatasetRequirements(
    expected_total=2,
    expected_per_venue=1,
    required_venues=("ICLR2024", "ICML2025"),
    publication=False,
)


def test_fixture_preflight_counts_sources_hashes_and_decisions():
    result = preflight_dataset(FIXTURE, REQUIREMENTS)

    assert result.ok
    assert not result.publication_ready
    assert result.counts["total_complete"] == 2
    assert len(result.hashes) == 14
    assert {paper.decision for paper in result.papers} == {"Accept (Poster)", "Reject"}
    assert all(paper.human_review_count == 2 for paper in result.papers)


def test_production_preflight_never_silently_accepts_fixture():
    result = preflight_dataset(FIXTURE)

    assert not result.ok
    assert any("expected exactly 1000" in error for error in result.errors)


def test_duplicate_paper_ids_are_rejected(tmp_path):
    data_root = tmp_path / "data"
    shutil.copytree(FIXTURE, data_root)
    source = data_root / "ICLR2024"
    target = data_root / "ICML2025"
    for directory in (
        "papers",
        "human_reviews",
        "sea",
        "reviewer2",
        "tree",
        "deepreview",
        "cyclereview",
    ):
        original = next((source / directory).iterdir())
        suffix = original.name.removeprefix("paper_accept")
        shutil.copy2(original, target / directory / f"paper_accept{suffix}")
        for existing in list((target / directory).glob("paper_reject*")):
            existing.unlink()

    result = preflight_dataset(data_root, REQUIREMENTS)

    assert not result.ok
    assert any("duplicate paper ID" in error for error in result.errors)


def test_malformed_human_review_is_reported(tmp_path):
    data_root = tmp_path / "data"
    shutil.copytree(FIXTURE, data_root)
    path = data_root / "ICLR2024" / "human_reviews" / "paper_accept.json"
    path.write_text(json.dumps({"reviews": [{"Weaknesses": ""}]}), encoding="utf-8")

    result = preflight_dataset(data_root, REQUIREMENTS)

    assert not result.ok
    assert any("malformed review" in error for error in result.errors)


def test_exact_source_matching_does_not_accept_prefixes(tmp_path):
    folder = tmp_path / "reviews"
    folder.mkdir()
    (folder / "paper_10.txt").write_text("review", encoding="utf-8")

    path, matches = find_exact_review_path(folder, "paper_1")

    assert path is None
    assert matches == []


def test_multiple_exact_source_files_are_ambiguous(tmp_path):
    folder = tmp_path / "reviews"
    folder.mkdir()
    (folder / "paper.txt").write_text("one", encoding="utf-8")
    (folder / "paper.json").write_text("{}", encoding="utf-8")

    path, matches = find_exact_review_path(folder, "paper")

    assert path is None
    assert len(matches) == 2
