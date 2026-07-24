from validation.io import redact_secrets
from validation.judges import (
    JudgeSpec,
    contamination_sensitivity_report,
    mask_metadata,
    prompt_cache_key,
    run_judges,
)
from validation.novelty_fulltext import (
    cache_pdf_bytes,
    normalize_fulltext_inputs,
    process_fulltext_candidates,
    select_relevant_passages,
)


def specs():
    return [
        JudgeSpec(
            "gemini", "gemini", "gemini-2.5-flash-lite", "gemini-2.5-flash-lite", {}
        ),
        JudgeSpec("mimo", "mimo", "mimo-v2.5-pro", "mimo-v2.5-pro", {}),
        JudgeSpec("gpt-4o", "azure", "gpt-4o-2024-11-20", "gpt-4o-2024-11-20", {}),
    ]


def test_prompt_cache_key_covers_input_prompt_provider_and_deployment():
    item = {"item_id": "one", "prompt": "text"}
    base = prompt_cache_key(item, "prompt-a", "gemini", "deployment-a")

    assert base != prompt_cache_key(item, "prompt-b", "gemini", "deployment-a")
    assert base != prompt_cache_key(item, "prompt-a", "mimo", "deployment-a")
    assert base != prompt_cache_key(item, "prompt-a", "gemini", "deployment-b")
    assert base != prompt_cache_key(
        {**item, "prompt": "changed"}, "prompt-a", "gemini", "deployment-a"
    )


def test_mock_judges_cache_and_resume_without_calls(tmp_path):
    items = [{"item_id": "I1", "paper_id": "P1", "system": "sea", "prompt": "judge"}]

    first, first_stats = run_judges(
        items, specs(), prompt="frozen", cache_dir=tmp_path / "cache", mock=True
    )
    second, second_stats = run_judges(
        items, specs(), prompt="frozen", cache_dir=tmp_path / "cache", mock=True
    )

    assert len(first) == len(second) == 3
    assert first_stats == {"cache_hits": 0, "model_calls": 3, "failures": 0}
    assert second_stats == {"cache_hits": 3, "model_calls": 0, "failures": 0}


def test_metadata_masking_and_secret_redaction():
    masked = mask_metadata(
        {
            "item_id": "I1",
            "metadata": {"title": "Title", "authors": ["Person"], "doi": "10.1234/ABC"},
            "content": "See arXiv: 2401.12345 and 10.1234/ABC.",
        }
    )
    redacted = redact_secrets(
        {"api_key": "sk-secret", "nested": {"authorization": "Bearer abcdef"}}
    )

    assert masked["metadata"]["title"] == "<masked>"
    assert "<masked-doi>" in masked["content"]
    assert "<masked-arxiv>" in masked["content"]
    assert redacted["api_key"] == "<redacted>"
    assert redacted["nested"]["authorization"] == "<redacted>"


def test_pdf_cache_is_content_addressed_and_checked(tmp_path):
    checksum, path = cache_pdf_bytes(b"%PDF synthetic", tmp_path)
    second_checksum, second_path = cache_pdf_bytes(b"%PDF synthetic", tmp_path)

    assert checksum == second_checksum
    assert path == second_path
    assert path.name == f"{checksum}.pdf"


def test_fulltext_falls_back_to_abstract_with_reason(tmp_path):
    records = [
        {
            "paper_id": "P1",
            "claim_id": "C1",
            "claim": "bounded optimization",
            "candidates": [
                {
                    "paperId": "R1",
                    "abstract": "A bounded optimization method.",
                    "openAccessPdf": None,
                }
            ],
        }
    ]

    rows = process_fulltext_candidates(
        records,
        tmp_path / "results.jsonl",
        tmp_path / "cache",
        offline=True,
        verify=lambda item: {"label": "partial"},
    )

    assert rows[0]["evidence_scope"] == "abstract_only"
    assert rows[0]["failure_reason"] == "openAccessPdf_unavailable"
    assert rows[0]["fulltext_conclusion"] == {"label": "partial"}


def test_relevant_passage_selection_is_deterministic():
    text = (
        "This paragraph discusses unrelated classification.\n\n"
        "We introduce bounded optimization with a projected update.\n\n"
        "Another unrelated paragraph."
    )

    first = select_relevant_passages("bounded optimization", text, limit=1)
    second = select_relevant_passages("bounded optimization", text, limit=1)

    assert first == second
    assert "bounded optimization" in first[0]


def test_contamination_report_separates_older_and_newer_cohorts():
    unmasked = [
        {
            "item_id": "I1",
            "paper_id": "P1",
            "judge": "gemini",
            "cohort": "older",
            "score": 1,
        },
        {
            "item_id": "I2",
            "paper_id": "P2",
            "judge": "gemini",
            "cohort": "newer",
            "score": 0,
        },
    ]
    masked = [
        {
            "item_id": "I1",
            "paper_id": "P1",
            "judge": "gemini",
            "cohort": "older",
            "score": 0,
        },
        {
            "item_id": "I2",
            "paper_id": "P2",
            "judge": "gemini",
            "cohort": "newer",
            "score": 1,
        },
    ]

    report = contamination_sensitivity_report(unmasked, masked, iterations=20, seed=3)

    assert report["paired_item_judge_count"] == 2
    assert set(report["score_shift_by_cohort"]) == {"older", "newer"}
    assert "proxy" in report["interpretation"]


def test_cached_task_outputs_expand_to_claim_level_fulltext_inputs():
    records = [
        {
            "paper_id": "P1",
            "task1": {
                "review": {
                    "novelty_claims": [{"claim_id": "C1", "text": "A novelty claim"}]
                }
            },
            "task2": {
                "candidate_pool_top30": [
                    {
                        "cand_id": "R1",
                        "abstract": "Prior evidence",
                        "open_access_pdf_url": "https://example.test/paper.pdf",
                    }
                ]
            },
            "task3": {
                "aggregated": [{"review_sentence_id": "C1", "label": "SUPPORTED"}]
            },
        }
    ]

    expanded = normalize_fulltext_inputs(records)

    assert expanded[0]["claim_id"] == "C1"
    assert expanded[0]["candidates"][0]["verification"] == "SUPPORTED"
    assert (
        expanded[0]["candidates"][0]["open_access_pdf_url"]
        == "https://example.test/paper.pdf"
    )
