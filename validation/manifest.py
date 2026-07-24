from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from .constants import DEFAULT_SEED
from .io import atomic_write_json, git_commit, read_json, redact_secrets


def default_run_id(now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ")


class RunManifest:
    def __init__(
        self,
        run_dir: Path,
        *,
        repo_root: Path,
        seed: int = DEFAULT_SEED,
        create: bool = True,
    ) -> None:
        self.run_dir = run_dir
        self.path = run_dir / "run_manifest.json"
        self.repo_root = repo_root
        if self.path.exists():
            self.data = read_json(self.path)
        elif create:
            self.data = {
                "schema_version": 1,
                "run_id": run_dir.name,
                "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "git_commit": git_commit(repo_root),
                "random_seed": seed,
                "dataset_hashes": {},
                "prompt_hashes": {},
                "models": [],
                "commands": [],
                "input_counts": {},
                "output_counts": {},
                "selection": {},
                "gates": {},
            }
            self.save()
        else:
            raise FileNotFoundError(self.path)

    def save(self) -> None:
        atomic_write_json(self.path, redact_secrets(self.data))

    def record_command(
        self,
        command: str,
        *,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        status: str = "completed",
    ) -> None:
        self.data.setdefault("commands", []).append(
            {
                "command": command,
                "status": status,
                "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "inputs": inputs or {},
                "outputs": outputs or {},
            }
        )
        if inputs:
            self.data.setdefault("input_counts", {}).update(inputs)
        if outputs:
            self.data.setdefault("output_counts", {}).update(outputs)
        self.save()

    def record_model(self, model: dict[str, Any]) -> None:
        safe_model = redact_secrets(model)
        if safe_model not in self.data.setdefault("models", []):
            self.data["models"].append(safe_model)
        self.save()
