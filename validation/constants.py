from __future__ import annotations

DEFAULT_SEED = 20260724

VENUE_YEARS: dict[str, tuple[str, int]] = {
    "ICLR2024": ("ICLR", 2024),
    "ICLR2025": ("ICLR", 2025),
    "ICLR2026": ("ICLR", 2026),
    "ICML2025": ("ICML", 2025),
    "NeurIPS2025": ("NeurIPS", 2025),
}

HUMAN_SOURCE = "human_reviews"
LLM_SOURCES = ("sea", "reviewer2", "tree", "deepreview", "cyclereview")
REVIEW_SOURCES = (HUMAN_SOURCE, *LLM_SOURCES)

SOURCE_ALIASES = {
    "human": HUMAN_SOURCE,
    "human_reviews": HUMAN_SOURCE,
    "sea": "sea",
    "reviewer2": "reviewer2",
    "reviewer_2": "reviewer2",
    "tree": "tree",
    "treereview": "tree",
    "deepreview": "deepreview",
    "cyclereview": "cyclereview",
    "cycle_review": "cyclereview",
}

DECISION_SUPPORTED_VENUES = {"ICLR2024", "ICLR2025", "ICLR2026"}
VALID_SEVERITIES = {"critical", "minor"}
VALID_SUPPORT_LABELS = {"supported", "partial", "unsupported"}
VALID_ORDINAL_RATINGS = {1, 2, 3, 4, 5}
