import json
from pathlib import Path

from validation.io import read_jsonl
from validation.reuse import reuse_cached_results

FIXTURES = Path(__file__).parent / "fixtures"


def test_reuse_reads_real_nested_flaw_schema_and_original_review_order(tmp_path):
    fixture = json.loads((FIXTURES / "flaw_record.json").read_text(encoding="utf-8"))
    record = {
        "paper_id": fixture["paper_id"],
        "micro_flaws": {"micro_flaws": fixture["micro_flaws"]},
        "evaluations": {"evaluations": fixture["evaluations"]},
        "metrics_report": {},
    }
    cached = tmp_path / "cached" / "output_cfi_iclr2024_sea"
    cached.mkdir(parents=True)
    (cached / "all_papers_results.jsonl").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )

    summary = reuse_cached_results(
        tmp_path / "cached",
        tmp_path / "validation-run",
        data_root=FIXTURES / "validation_dataset",
        bootstrap_iterations=20,
    )
    rows = read_jsonl(
        tmp_path / "validation-run" / "cached" / "flaw_leave_one_out.jsonl"
    )
    llm = next(row for row in rows if row["reviewer_id"] == "LLM_Reviewer")

    assert summary["flaw_metric_rows"] == 3
    assert llm["venue_key"] == "ICLR2024"
    assert llm["ordered_flaw_ids"] == ["F2", "F1", "F3"]
