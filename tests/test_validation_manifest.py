import json
from pathlib import Path

from validation.manifest import RunManifest


def test_manifest_records_reproducibility_without_secrets(tmp_path):
    run_dir = tmp_path / "run"
    manifest = RunManifest(
        run_dir, repo_root=Path(__file__).resolve().parents[1], seed=7
    )
    manifest.data["dataset_hashes"] = {"paper.txt": "abc"}
    manifest.data["prompt_hashes"] = {"judge.txt": "def"}
    manifest.record_model(
        {
            "provider": "azure",
            "deployment_id": "gpt-4o-2024-11-20",
            "api_key": "secret",
        }
    )
    manifest.record_command("test", inputs={"papers": 2}, outputs={"rows": 6})

    payload = json.loads(manifest.path.read_text(encoding="utf-8"))

    assert payload["random_seed"] == 7
    assert payload["git_commit"]
    assert payload["dataset_hashes"] == {"paper.txt": "abc"}
    assert payload["models"][0]["api_key"] == "<redacted>"
    assert "secret" not in manifest.path.read_text(encoding="utf-8")
