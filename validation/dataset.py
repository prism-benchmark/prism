from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import REVIEW_SOURCES, VENUE_YEARS
from .io import sha256_file


@dataclass(frozen=True)
class DatasetRequirements:
    expected_total: int = 1000
    expected_per_venue: int = 200
    required_venues: tuple[str, ...] = tuple(VENUE_YEARS)
    publication: bool = True

    @classmethod
    def fixture(cls, venues: tuple[str, ...], total: int) -> DatasetRequirements:
        return cls(
            expected_total=total,
            expected_per_venue=total // len(venues),
            required_venues=venues,
            publication=False,
        )


@dataclass
class PaperRecord:
    paper_id: str
    venue_key: str
    venue: str
    year: int
    decision: str | None
    paper_path: Path
    review_paths: dict[str, Path]
    human_review_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "venue_key": self.venue_key,
            "venue": self.venue,
            "year": self.year,
            "decision": self.decision,
            "paper_path": str(self.paper_path),
            "review_paths": {
                key: str(value) for key, value in self.review_paths.items()
            },
            "human_review_count": self.human_review_count,
        }


@dataclass
class PreflightResult:
    ok: bool
    publication_ready: bool
    papers: list[PaperRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    hashes: dict[str, str] = field(default_factory=dict)
    counts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "publication_ready": self.publication_ready,
            "errors": self.errors,
            "warnings": self.warnings,
            "counts": self.counts,
            "hashes": self.hashes,
            "papers": [paper.to_dict() for paper in self.papers],
        }


def paper_id_from_path(path: Path) -> str:
    name = path.name
    for suffix in ("_review.json", ".grobid.txt", ".json", ".txt"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _candidate_review_paths(folder: Path, paper_id: str) -> list[Path]:
    return [
        folder / f"{paper_id}.txt",
        folder / f"{paper_id}.json",
        folder / f"{paper_id}_review.json",
    ]


def find_exact_review_path(
    folder: Path, paper_id: str
) -> tuple[Path | None, list[Path]]:
    matches = [
        path for path in _candidate_review_paths(folder, paper_id) if path.is_file()
    ]
    return (matches[0] if len(matches) == 1 else None), matches


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _human_payload(path: Path) -> tuple[bool, int, str | None, str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, 0, None, str(exc)
    if not isinstance(payload, dict):
        return False, 0, None, "human review payload must be an object"
    reviews = payload.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        return False, 0, None, "human review payload has no reviews"
    valid_count = sum(
        1
        for review in reviews
        if isinstance(review, dict)
        and any(_has_text(value) for value in review.values())
    )
    if valid_count != len(reviews):
        return (
            False,
            valid_count,
            None,
            "one or more human reviews are empty or malformed",
        )
    decision = payload.get("Decision") or payload.get("decision")
    return (
        True,
        valid_count,
        str(decision).strip() if _has_text(decision) else None,
        None,
    )


def _valid_generated_review(path: Path, source: str) -> tuple[bool, str | None]:
    try:
        if path.suffix == ".txt":
            return (bool(path.read_text(encoding="utf-8").strip()), "empty review")
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, str(exc)
    if not isinstance(payload, dict):
        return False, "review payload must be an object"
    if source == "tree":
        return _has_text(payload.get("full_review")), "missing full_review"
    generated = payload.get("generated_review")
    if source == "deepreview":
        valid = isinstance(generated, list) and any(
            isinstance(group, dict)
            and isinstance(group.get("reviews"), list)
            and any(
                isinstance(review, dict) and _has_text(review.get("text"))
                for review in group["reviews"]
            )
            for group in generated
        )
        return valid, "missing generated_review reviews"
    if source == "cyclereview" and isinstance(generated, dict):
        valid = _has_text(generated.get("content")) or (
            isinstance(generated.get("reviews"), list)
            and any(
                _has_text(review)
                or (
                    isinstance(review, dict)
                    and any(_has_text(value) for value in review.values())
                )
                for review in generated["reviews"]
            )
        )
        return valid, "missing generated_review content"
    valid = any(
        _has_text(payload.get(key))
        for key in ("full_review", "review", "content", "text")
    )
    return valid, "missing review text"


def _paper_paths(papers_dir: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(papers_dir.iterdir()) if papers_dir.is_dir() else []:
        if not path.is_file() or not (
            path.name.endswith(".txt") or path.name.endswith(".grobid.txt")
        ):
            continue
        paper_id = paper_id_from_path(path)
        if paper_id in result:
            raise ValueError(
                f"duplicate paper text for ID {paper_id}: {result[paper_id]}, {path}"
            )
        result[paper_id] = path
    return result


def preflight_dataset(
    data_root: Path,
    requirements: DatasetRequirements | None = None,
    *,
    compute_hashes: bool = True,
) -> PreflightResult:
    requirements = requirements or DatasetRequirements()
    data_root = data_root.expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []
    papers: list[PaperRecord] = []
    hashes: dict[str, str] = {}
    venue_counts: dict[str, int] = {}
    seen_ids: dict[str, str] = {}

    if not data_root.is_dir():
        return PreflightResult(
            ok=False,
            publication_ready=False,
            errors=[f"dataset root does not exist: {data_root}"],
            counts={"total": 0, "by_venue": {}},
        )

    for venue_key in requirements.required_venues:
        venue_root = data_root / venue_key
        if venue_key not in VENUE_YEARS:
            errors.append(f"unknown venue-year key: {venue_key}")
            continue
        venue, year = VENUE_YEARS[venue_key]
        required_dirs = ("papers", *REVIEW_SOURCES)
        for directory in required_dirs:
            if not (venue_root / directory).is_dir():
                errors.append(f"{venue_key}: missing directory {directory}")
        papers_dir = venue_root / "papers"
        if not papers_dir.is_dir():
            venue_counts[venue_key] = 0
            continue
        try:
            venue_papers = _paper_paths(papers_dir)
        except ValueError as exc:
            errors.append(str(exc))
            venue_papers = {}
        venue_counts[venue_key] = len(venue_papers)
        if len(venue_papers) != requirements.expected_per_venue:
            errors.append(
                f"{venue_key}: expected {requirements.expected_per_venue} papers, "
                f"found {len(venue_papers)}"
            )

        for paper_id, paper_path in venue_papers.items():
            if paper_id in seen_ids:
                errors.append(
                    f"duplicate paper ID {paper_id!r} in {seen_ids[paper_id]} and {venue_key}"
                )
                continue
            seen_ids[paper_id] = venue_key
            try:
                paper_text = paper_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                errors.append(f"{venue_key}/{paper_id}: unreadable paper text: {exc}")
                continue
            if not paper_text.strip():
                errors.append(f"{venue_key}/{paper_id}: empty paper text")
                continue

            review_paths: dict[str, Path] = {}
            human_count = 0
            decision: str | None = None
            complete = True
            for source in REVIEW_SOURCES:
                folder = venue_root / source
                if not folder.is_dir():
                    complete = False
                    continue
                path, matches = find_exact_review_path(folder, paper_id)
                if len(matches) > 1:
                    errors.append(
                        f"{venue_key}/{paper_id}/{source}: multiple exact source files: "
                        + ", ".join(item.name for item in matches)
                    )
                    complete = False
                    continue
                if path is None:
                    errors.append(f"{venue_key}/{paper_id}: missing {source} review")
                    complete = False
                    continue
                if source == "human_reviews":
                    valid, human_count, decision, reason = _human_payload(path)
                else:
                    valid, reason = _valid_generated_review(path, source)
                if not valid:
                    errors.append(
                        f"{venue_key}/{paper_id}/{source}: malformed review"
                        + (f" ({reason})" if reason else "")
                    )
                    complete = False
                    continue
                review_paths[source] = path

            if complete:
                papers.append(
                    PaperRecord(
                        paper_id=paper_id,
                        venue_key=venue_key,
                        venue=venue,
                        year=year,
                        decision=decision,
                        paper_path=paper_path,
                        review_paths=review_paths,
                        human_review_count=human_count,
                    )
                )

    if len(seen_ids) != requirements.expected_total:
        errors.append(
            f"dataset: expected exactly {requirements.expected_total} unique paper IDs, "
            f"found {len(seen_ids)}"
        )
    if len(papers) != requirements.expected_total:
        errors.append(
            f"dataset: expected {requirements.expected_total} complete paper/source sets, "
            f"found {len(papers)}"
        )

    if compute_hashes:
        for paper in papers:
            for path in (paper.paper_path, *paper.review_paths.values()):
                relative = path.relative_to(data_root).as_posix()
                hashes[relative] = sha256_file(path)

    if not requirements.publication:
        warnings.append("fixture profile: results are not publication-ready")
    ok = not errors
    return PreflightResult(
        ok=ok,
        publication_ready=ok and requirements.publication,
        papers=papers,
        errors=errors,
        warnings=warnings,
        hashes=hashes,
        counts={
            "total_discovered": len(seen_ids),
            "total_complete": len(papers),
            "by_venue": venue_counts,
            "source_sets_expected": requirements.expected_total * len(REVIEW_SOURCES),
            "source_sets_complete": len(papers) * len(REVIEW_SOURCES),
        },
    )
