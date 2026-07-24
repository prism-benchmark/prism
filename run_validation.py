#!/usr/bin/env python3
"""Reproducible validation CLI for the PRISM reviewer benchmark."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from validation.annotations import export_annotation_bundles, import_annotations
from validation.constants import DEFAULT_SEED, VENUE_YEARS
from validation.dataset import DatasetRequirements, preflight_dataset
from validation.io import (
    canonical_json,
    content_hash,
    read_jsonl,
    write_json,
)
from validation.judges import (
    JudgeSpec,
    contamination_sensitivity_report,
    run_judges,
    write_judge_outputs,
)
from validation.manifest import RunManifest, default_run_id
from validation.novelty_fulltext import (
    normalize_fulltext_inputs,
    process_fulltext_candidates,
)
from validation.reporting import generate_report
from validation.reuse import reuse_cached_results
from validation.sampling import sample_audit_papers

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "validation"
DEFAULT_PROMPT = REPO_ROOT / "validation" / "prompts" / "novelty_judge_v1.txt"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-id", help="Versioned run identifier; defaults to newest run."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Validation output root.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)


def _add_dataset(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ["DATA_ROOT"]) if os.environ.get("DATA_ROOT") else None,
        help="Canonical 1,000-paper DATA_ROOT.",
    )
    parser.add_argument(
        "--fixture-profile",
        action="store_true",
        help="Explicit non-publication profile for the synthetic fixture.",
    )
    parser.add_argument("--fixture-total", type=int, default=2, help=argparse.SUPPRESS)
    parser.add_argument(
        "--fixture-per-venue", type=int, default=1, help=argparse.SUPPRESS
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser(
        "preflight", help="Validate the complete dataset."
    )
    _add_common(preflight)
    _add_dataset(preflight)
    preflight.add_argument("--skip-hashes", action="store_true")

    reuse = subparsers.add_parser(
        "reuse-results", help="Normalize cached results without new model calls."
    )
    _add_common(reuse)
    reuse.add_argument(
        "--cached-root",
        type=Path,
        default=REPO_ROOT / "output",
        help="Read-only root containing prior results.",
    )
    reuse.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ["DATA_ROOT"]) if os.environ.get("DATA_ROOT") else None,
        help="Optional canonical dataset root used to recover original review order.",
    )
    reuse.add_argument("--bootstrap-iterations", type=int, default=2000)

    export = subparsers.add_parser(
        "export-annotations", help="Select the audit and create blinded bundles."
    )
    _add_common(export)
    _add_dataset(export)
    export.add_argument("--per-venue", type=int, default=20)

    import_cmd = subparsers.add_parser(
        "import-annotations",
        help="Validate two-expert submissions and create adjudication.",
    )
    _add_common(import_cmd)
    import_cmd.add_argument("--tasks-dir", type=Path)
    import_cmd.add_argument("--submissions", type=Path, required=True)
    import_cmd.add_argument(
        "--adjudications",
        type=Path,
        help="Optional completed third-expert disagreement resolutions.",
    )
    import_cmd.add_argument("--minimum-kappa", type=float, default=0.4)

    judges = subparsers.add_parser(
        "run-judges", help="Run three pinned judges with resumable caches."
    )
    _add_common(judges)
    judges.add_argument("--inputs", type=Path, required=True)
    judges.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    judges.add_argument("--phase", choices=("single", "pilot", "full"), default="pilot")
    judges.add_argument("--mock", action="store_true")
    judges.add_argument("--confirm-live", action="store_true")
    judges.add_argument("--masked-metadata", action="store_true")
    judges.add_argument("--bootstrap-iterations", type=int, default=2000)

    novelty = subparsers.add_parser(
        "run-novelty-fulltext",
        help="Retrieve top candidate PDFs and rerun evidence verification.",
    )
    _add_common(novelty)
    novelty.add_argument("--inputs", type=Path, required=True)
    novelty.add_argument("--top-k", type=int, default=3)
    novelty.add_argument("--offline", action="store_true")
    novelty.add_argument("--mock", action="store_true")
    novelty.add_argument("--confirm-live", action="store_true")

    report = subparsers.add_parser(
        "report", help="Generate JSON, CSV, and LaTeX summaries."
    )
    _add_common(report)
    return parser.parse_args(argv)


def _run_dir(args: argparse.Namespace, *, new: bool = False) -> Path:
    output_root = args.output_root.expanduser().resolve()
    if args.run_id:
        return output_root / args.run_id
    if not new and output_root.is_dir():
        candidates = sorted(
            path
            for path in output_root.iterdir()
            if path.is_dir() and (path / "run_manifest.json").is_file()
        )
        if candidates:
            return candidates[-1]
    return output_root / default_run_id()


def _requirements(args: argparse.Namespace) -> DatasetRequirements:
    if not args.fixture_profile:
        return DatasetRequirements()
    if args.data_root is None:
        raise ValueError("--data-root is required")
    venues = tuple(
        venue for venue in VENUE_YEARS if (args.data_root.expanduser() / venue).is_dir()
    )
    if not venues:
        raise ValueError("fixture profile found no recognized venue directories")
    return DatasetRequirements(
        expected_total=args.fixture_total,
        expected_per_venue=args.fixture_per_venue,
        required_venues=venues,
        publication=False,
    )


def _preflight(args: argparse.Namespace, run_dir: Path) -> tuple[Any, RunManifest]:
    if args.data_root is None:
        raise ValueError("--data-root or DATA_ROOT is required")
    result = preflight_dataset(
        args.data_root,
        _requirements(args),
        compute_hashes=not getattr(args, "skip_hashes", False),
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "preflight.json", result.to_dict())
    manifest = RunManifest(run_dir, repo_root=REPO_ROOT, seed=args.seed)
    manifest.data["dataset_hashes"] = result.hashes
    manifest.data["gates"]["dataset_complete"] = result.ok
    manifest.data["gates"]["publication_profile"] = result.publication_ready
    manifest.record_command(
        "preflight",
        inputs={"papers_discovered": result.counts.get("total_discovered", 0)},
        outputs={"complete_paper_source_sets": result.counts.get("total_complete", 0)},
        status="completed" if result.ok else "failed",
    )
    return result, manifest


def _load_config() -> dict[str, Any]:
    from llm_client import load_llm_config

    return load_llm_config()


def _judge_specs(config: dict[str, Any]) -> list[JudgeSpec]:
    providers = config.get("providers") or {}
    defaults = config.get("provider_defaults") or {}

    def model(provider: str, fallback: str) -> str:
        return str((defaults.get(provider) or {}).get("default_model") or fallback)

    azure_deployment = str(
        (providers.get("azure") or {}).get("deployment") or model("azure", "gpt-4o")
    )
    return [
        JudgeSpec(
            name="gemini",
            provider="gemini",
            deployment_id=model("gemini", ""),
            model=model("gemini", ""),
            config=providers.get("gemini") or {},
        ),
        JudgeSpec(
            name="mimo",
            provider="mimo",
            deployment_id=model("mimo", ""),
            model=model("mimo", ""),
            config=providers.get("mimo") or {},
        ),
        JudgeSpec(
            name="gpt-4o",
            provider="azure",
            deployment_id=azure_deployment,
            model=azure_deployment,
            config=providers.get("azure") or {},
        ),
    ]


def _client_factory(spec: JudgeSpec) -> Any:
    from llm_client import PRISMLLMClient

    config = spec.config
    return PRISMLLMClient(
        provider=spec.provider,
        model=spec.model,
        deployment=spec.deployment_id if spec.provider == "azure" else None,
        api_key=config.get("api_key"),
        api_keys=config.get("api_keys"),
        base_url=config.get("base_url") or config.get("endpoint"),
        api_version=config.get("api_version", "2024-10-21"),
        temperature=0,
        max_tokens=800,
        label=f"validation:{spec.name}",
    )


def command_preflight(args: argparse.Namespace) -> int:
    run_dir = _run_dir(args, new=True)
    result, _ = _preflight(args, run_dir)
    print(f"run_id={run_dir.name}")
    print(
        f"complete={result.counts.get('total_complete', 0)} expected={_requirements(args).expected_total}"
    )
    for error in result.errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return 0 if result.ok else 2


def command_reuse(args: argparse.Namespace) -> int:
    run_dir = _run_dir(args)
    manifest = RunManifest(run_dir, repo_root=REPO_ROOT, seed=args.seed)
    summary = reuse_cached_results(
        args.cached_root,
        run_dir,
        data_root=args.data_root,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    manifest.data["gates"]["cached_reanalysis_complete"] = True
    manifest.record_command(
        "reuse-results",
        inputs={"files_scanned": summary["files_scanned"]},
        outputs=summary,
    )
    print(canonical_json(summary))
    return 0


def command_export(args: argparse.Namespace) -> int:
    run_dir = _run_dir(args)
    result, manifest = _preflight(args, run_dir)
    if not result.ok:
        print("annotation export stopped: dataset preflight failed", file=sys.stderr)
        return 2
    per_venue = args.fixture_per_venue if args.fixture_profile else args.per_venue
    selected, strata = sample_audit_papers(
        result.papers, per_venue=per_venue, seed=args.seed
    )
    counts = export_annotation_bundles(
        selected, run_dir / "annotations", seed=args.seed
    )
    manifest.data["selection"] = {
        "seed": args.seed,
        "per_venue_year": per_venue,
        "selected_paper_ids": [paper.paper_id for paper in selected],
        "strata": strata,
    }
    manifest.data["gates"]["audit_sample_complete"] = (
        len(selected) == 100 and not args.fixture_profile
    )
    manifest.record_command(
        "export-annotations",
        inputs={"eligible_papers": len(result.papers)},
        outputs=counts,
    )
    print(canonical_json(counts))
    return 0


def command_import(args: argparse.Namespace) -> int:
    run_dir = _run_dir(args)
    manifest = RunManifest(run_dir, repo_root=REPO_ROOT, seed=args.seed)
    tasks_dir = args.tasks_dir or run_dir / "annotations" / "tasks"
    try:
        result = import_annotations(
            tasks_dir,
            args.submissions,
            run_dir / "annotations" / "import",
            args.adjudications,
        )
    except (TypeError, ValueError) as exc:
        manifest.record_command("import-annotations", status="failed")
        print(str(exc), file=sys.stderr)
        return 2
    agreement_values = [
        value
        for value in result["agreement"].values()
        if isinstance(value, (int, float))
    ]
    rubric_clear = (
        bool(agreement_values) and min(agreement_values) >= args.minimum_kappa
    )
    manifest.data["gates"]["annotation_rubric_clear"] = rubric_clear
    manifest.data["gates"]["expert_adjudication_complete"] = (
        result["adjudication_task_count"] == 0
        or result["adjudicated_paper_count"] == result["paper_count"]
    )
    manifest.record_command(
        "import-annotations",
        inputs={"submissions": result["submission_count"]},
        outputs={"adjudication_tasks": result["adjudication_task_count"]},
        status="completed" if rubric_clear else "stopped_ambiguous_rubric",
    )
    print(canonical_json(result))
    if not rubric_clear:
        print(
            "annotation run stopped: agreement indicates an ambiguous rubric",
            file=sys.stderr,
        )
        return 3
    return 0


def command_judges(args: argparse.Namespace) -> int:
    if not args.mock and not args.confirm_live:
        print("live judge inference requires --confirm-live", file=sys.stderr)
        return 2
    run_dir = _run_dir(args)
    manifest = RunManifest(run_dir, repo_root=REPO_ROOT, seed=args.seed)
    if args.phase == "full" and not manifest.data["gates"].get("judge_pilot_passed"):
        print(
            "full judge run stopped: a successful 10-paper pilot is required",
            file=sys.stderr,
        )
        return 3
    items = read_jsonl(args.inputs)
    if args.phase == "single":
        items = items[:1]
    elif args.phase == "pilot":
        paper_ids: list[str] = []
        chosen: list[dict[str, Any]] = []
        for item in items:
            paper_id = str(item.get("paper_id") or item.get("item_id"))
            if paper_id not in paper_ids:
                if len(paper_ids) >= 10:
                    continue
                paper_ids.append(paper_id)
            chosen.append(item)
        items = chosen
        if not args.mock and len(paper_ids) != 10:
            print(
                f"live pilot stopped: expected exactly 10 unique papers, found {len(paper_ids)}",
                file=sys.stderr,
            )
            return 3
    prompt = args.prompt.read_text(encoding="utf-8")
    specs = _judge_specs(_load_config())
    rows, stats = run_judges(
        items,
        specs,
        prompt=prompt,
        cache_dir=run_dir / "cache" / "judges",
        client_factory=_client_factory,
        mock=args.mock,
        masked=args.masked_metadata,
    )
    output_dir = run_dir / "judges" / ("masked" if args.masked_metadata else "unmasked")
    write_judge_outputs(output_dir, rows, stats)
    if args.masked_metadata:
        unmasked_path = run_dir / "judges" / "unmasked" / "judge_results.jsonl"
        if unmasked_path.is_file():
            write_json(
                run_dir / "judges" / "contamination_sensitivity.json",
                contamination_sensitivity_report(
                    read_jsonl(unmasked_path),
                    rows,
                    seed=args.seed,
                    iterations=args.bootstrap_iterations,
                ),
            )
    expected = len(items) * len(specs)
    missing = stats["failures"]
    missing_rate = missing / expected if expected else 1.0
    passed = expected > 0 and missing_rate <= 0.05
    if args.phase == "pilot":
        if args.mock:
            manifest.data["gates"]["judge_mock_passed"] = passed
        else:
            manifest.data["gates"]["judge_pilot_passed"] = passed
    elif args.phase == "full":
        manifest.data["gates"]["judge_full_run_passed"] = passed
    manifest.data["prompt_hashes"][args.prompt.name] = content_hash(prompt)
    for spec in specs:
        manifest.record_model(spec.public_dict())
    manifest.record_command(
        "run-judges",
        inputs={"judge_items": len(items), "expected_outputs": expected},
        outputs={"judge_outputs": len(rows) - missing, **stats},
        status="completed" if passed else "stopped_missing_outputs",
    )
    print(
        canonical_json(
            {**stats, "expected_outputs": expected, "missing_rate": missing_rate}
        )
    )
    if not passed:
        print(
            "judge run stopped: more than 5% of expected outputs are missing",
            file=sys.stderr,
        )
        return 3
    return 0


def command_fulltext(args: argparse.Namespace) -> int:
    if not args.mock and not args.confirm_live:
        print("live full-text verification requires --confirm-live", file=sys.stderr)
        return 2
    run_dir = _run_dir(args)
    manifest = RunManifest(run_dir, repo_root=REPO_ROOT, seed=args.seed)
    records = normalize_fulltext_inputs(read_jsonl(args.inputs))

    def mock_verify(item: dict[str, Any]) -> dict[str, Any]:
        value = int(content_hash(item)[:8], 16) % 3
        return {
            "label": ("unsupported", "partial", "supported")[value],
            "score": value - 1,
            "mode": "mock",
        }

    verify = mock_verify if args.mock else None
    if not args.mock:
        spec = _judge_specs(_load_config())[-1]
        client = _client_factory(spec)
        prompt = DEFAULT_PROMPT.read_text(encoding="utf-8")

        def live_verify(item: dict[str, Any]) -> dict[str, Any]:
            raw = client.generate_text(
                prompt,
                canonical_json(item),
                response_format={"type": "json_object"},
                temperature=0,
                model=spec.deployment_id,
            )
            import json

            return json.loads(raw)

        verify = live_verify
        manifest.record_model(spec.public_dict())
        manifest.data["prompt_hashes"][DEFAULT_PROMPT.name] = content_hash(prompt)
    rows = process_fulltext_candidates(
        records,
        run_dir / "novelty_fulltext" / "results.jsonl",
        run_dir / "cache" / "fulltext",
        top_k=args.top_k,
        offline=args.offline,
        verify=verify,
    )
    fulltext = sum(row["evidence_scope"] == "full_text" for row in rows)
    abstract_only = len(rows) - fulltext
    manifest.data["gates"]["novelty_fulltext_run_complete"] = bool(rows)
    manifest.record_command(
        "run-novelty-fulltext",
        inputs={"claims": len(records)},
        outputs={
            "candidate_results": len(rows),
            "full_text": fulltext,
            "abstract_only": abstract_only,
        },
    )
    print(
        canonical_json(
            {
                "candidate_results": len(rows),
                "full_text": fulltext,
                "abstract_only": abstract_only,
            }
        )
    )
    return 0


def command_report(args: argparse.Namespace) -> int:
    run_dir = _run_dir(args)
    manifest = RunManifest(run_dir, repo_root=REPO_ROOT, seed=args.seed)
    report = generate_report(run_dir, llm_config=_load_config())
    manifest.record_command(
        "report", outputs={"paper_update_allowed": report["paper_update_allowed"]}
    )
    print(canonical_json(report))
    return 0


COMMANDS = {
    "preflight": command_preflight,
    "reuse-results": command_reuse,
    "export-annotations": command_export,
    "import-annotations": command_import,
    "run-judges": command_judges,
    "run-novelty-fulltext": command_fulltext,
    "report": command_report,
}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (OSError, TypeError, ValueError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
