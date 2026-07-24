from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Iterable

from .constants import DECISION_SUPPORTED_VENUES, DEFAULT_SEED
from .dataset import PaperRecord


def decision_bucket(decision: str | None) -> str:
    normalized = (decision or "").strip().lower()
    if not normalized:
        return "unknown"
    if "reject" in normalized:
        return "reject"
    if any(label in normalized for label in ("accept", "oral", "spotlight", "poster")):
        return "accept"
    return normalized


def _proportional_quotas(counts: Counter[str], total: int) -> dict[str, int]:
    population = sum(counts.values())
    if total > population:
        raise ValueError(f"cannot sample {total} items from population {population}")
    raw = {key: total * count / population for key, count in counts.items()}
    quotas = {key: min(counts[key], int(value)) for key, value in raw.items()}
    remaining = total - sum(quotas.values())
    order = sorted(
        counts,
        key=lambda key: (raw[key] - quotas[key], counts[key], key),
        reverse=True,
    )
    while remaining:
        progressed = False
        for key in order:
            if quotas[key] < counts[key]:
                quotas[key] += 1
                remaining -= 1
                progressed = True
                if not remaining:
                    break
        if not progressed:
            raise ValueError("could not allocate sampling quotas")
    return quotas


def sample_audit_papers(
    papers: Iterable[PaperRecord],
    *,
    per_venue: int = 20,
    seed: int = DEFAULT_SEED,
) -> tuple[list[PaperRecord], list[dict[str, str | int]]]:
    grouped: dict[str, list[PaperRecord]] = defaultdict(list)
    for paper in papers:
        grouped[paper.venue_key].append(paper)
    selected: list[PaperRecord] = []
    strata: list[dict[str, str | int]] = []
    for venue_key in sorted(grouped):
        population = sorted(grouped[venue_key], key=lambda paper: paper.paper_id)
        if len(population) < per_venue:
            raise ValueError(
                f"{venue_key}: cannot select {per_venue} from {len(population)} papers"
            )
        venue_rng = random.Random(f"{seed}:{venue_key}")
        if venue_key in DECISION_SUPPORTED_VENUES:
            by_decision: dict[str, list[PaperRecord]] = defaultdict(list)
            for paper in population:
                by_decision[decision_bucket(paper.decision)].append(paper)
            quotas = _proportional_quotas(
                Counter({key: len(value) for key, value in by_decision.items()}),
                per_venue,
            )
            venue_selection: list[PaperRecord] = []
            for bucket in sorted(by_decision):
                candidates = sorted(
                    by_decision[bucket], key=lambda paper: paper.paper_id
                )
                venue_rng.shuffle(candidates)
                chosen = candidates[: quotas[bucket]]
                venue_selection.extend(chosen)
                strata.extend(
                    {
                        "paper_id": paper.paper_id,
                        "venue_key": venue_key,
                        "decision_stratum": bucket,
                    }
                    for paper in chosen
                )
        else:
            candidates = population[:]
            venue_rng.shuffle(candidates)
            venue_selection = candidates[:per_venue]
            strata.extend(
                {
                    "paper_id": paper.paper_id,
                    "venue_key": venue_key,
                    "decision_stratum": "venue_distribution",
                }
                for paper in venue_selection
            )
        selected.extend(sorted(venue_selection, key=lambda paper: paper.paper_id))
    return selected, strata
