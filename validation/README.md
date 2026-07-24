# PRISM reviewer validation

`run_validation.py` is the publication-validation entry point. Its production
preflight requires exactly 1,000 complete papers: 200 each from ICLR 2024,
ICLR 2025, ICLR 2026, ICML 2025, and NeurIPS 2025, with human reviews and all
five LLM review sources.

Typical sequence:

```bash
python run_validation.py preflight --data-root "$DATA_ROOT"
python run_validation.py reuse-results --cached-root output
python run_validation.py export-annotations --data-root "$DATA_ROOT"
python run_validation.py import-annotations --submissions annotations.jsonl
python run_validation.py run-judges --inputs judge_inputs.jsonl --phase pilot --confirm-live
python run_validation.py run-novelty-fulltext --inputs novelty_candidates.jsonl --confirm-live
python run_validation.py report
```

Every command writes only below `output/validation/<run_id>/`. Existing
experiment outputs are read-only inputs. Use `--run-id` to make all commands
join the same run; without it, non-preflight commands use the newest run.

The `--fixture-profile` and `--mock` options exist for offline tests and mark
the run as non-publication. Live judge calls require `--confirm-live`.

