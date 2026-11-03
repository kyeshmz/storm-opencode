import json
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

import run_batch


@pytest.fixture
def batch_runtime(monkeypatch, tmp_path):
    here = tmp_path / "integrations/opencode"
    shutil.copytree(run_batch.HERE / "topics", here / "topics")
    for name in ("run_batch.py", "run_costorm.py", "opencode_backend.py", "costorm_runner.py", "uv.lock"):
        (here / name).write_text("fixture runtime\n")
    monkeypatch.setattr(run_batch, "REPO", tmp_path)
    monkeypatch.setattr(run_batch, "HERE", here)
    monkeypatch.setattr(run_batch.signal, "signal", lambda *args: None)
    monkeypatch.setattr(run_batch.os, "killpg", lambda *args: None)
    return tmp_path


def fake_process_factory(commands, *, fail=False):
    class Process:
        pid = 987654321

        def __init__(self, command, **kwargs):
            commands.append(command)
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            (output / "run.json").write_text(json.dumps({
                "status": "failed" if fail else "completed",
                "api_attempts": {"generation": 1, "search": 1},
            }))

        def wait(self, timeout=None):
            assert timeout is None or 0 < timeout <= 1800
            return 1 if fail else 0
    return Process


def test_finite_batch_runs_seven_passes_with_frozen_inputs(batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands))
    run_batch.main(["--model", "fixture/model", "--study", "trees"])
    root = next((batch_runtime / "outputs/costorm-runs").iterdir())
    batch = json.loads((root / "batch.json").read_text())
    assert batch["schema"] == "opencode-costorm-batch/1"
    assert batch["model"] == "fixture/model"
    assert batch["variant"] is None
    assert batch["execution_status"] == "completed"
    assert len(commands) == 7
    assert all(p["status"] == "completed" for p in batch["passes"])
    assert "unreviewed" in batch["research_review_status"]
    assert sum(int(c[c.index("--max-calls") + 1]) for c in commands) == 820
    assert sum(int(c[c.index("--max-searches") + 1]) for c in commands) == 270
    assert all(str(root / "inputs") in c[c.index("--topic-file") + 1] for c in commands)
    assert all("--smoke" not in c for c in commands)
    assert all(c[c.index("--model") + 1] == "fixture/model" and "--variant" not in c for c in commands)
    frozen_names = {p.name for p in (root / "inputs").iterdir()}
    assert frozen_names == {
        "citrus-trees.txt", "citrus-trees-brief.md", "01-architecture.txt",
        "02-organ-geometry.txt", "03-materials.txt", "04-blender-construction.txt",
        "05-reference-calibration.txt", "06-validation.txt",
    }
    assert len(frozen_names) == 8


def test_batch_stops_on_first_failure_without_retry(batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands, fail=True))
    with pytest.raises(RuntimeError, match="No automatic retry"):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    root = next((batch_runtime / "outputs/costorm-runs").iterdir())
    batch = json.loads((root / "batch.json").read_text())
    assert batch["execution_status"] == "failed"
    assert len(commands) == 1
    assert batch["passes"][0]["status"] == "failed"
    assert all(p["status"] == "pending" for p in batch["passes"][1:])


def test_continuation_skips_completed_pass_and_preserves_limits_and_inputs(batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands))
    run_batch.main(["--model", "fixture/model", "--study", "trees"])
    parent = next((batch_runtime / "outputs/costorm-runs").iterdir())
    manifest = json.loads((parent / "batch.json").read_text())
    manifest["execution_status"] = "failed"
    for index, entry in enumerate(manifest["passes"]):
        entry["status"] = "completed" if index == 0 else "failed" if index == 1 else "pending"
        entry["api_attempts"] = {"generation": 1, "search": 1} if index < 2 else None
    (parent / "batch.json").write_text(json.dumps(manifest))
    original = (parent / "inputs/citrus-trees-brief.md").read_text()
    (batch_runtime / "integrations/opencode/topics/citrus-trees-brief.md").write_text("Changed after the original batch")
    commands.clear()
    run_batch.main(["--model", "fixture/model", "--continue-batch", str(parent)])
    pointer = json.loads((parent / "continuation.json").read_text())
    child = batch_runtime / pointer["batch"]
    continued = json.loads((child / "batch.json").read_text())
    assert len(commands) == 6
    assert continued["passes"][0]["id"] == "01-architecture"
    assert continued["chain_deadline_at"] == manifest["chain_deadline_at"]
    assert continued["previous_api_attempts"] == {"generation": 2, "search": 2}
    assert continued["cumulative_api_attempts"] == {"generation": 8, "search": 8}
    assert (child / "inputs/citrus-trees-brief.md").read_text() == original
    assert len(list((child / "inputs").iterdir())) == 8
    assert json.loads((parent / "batch.json").read_text())["execution_status"] == "failed"


def test_continuation_does_not_reset_expired_deadline(batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands, fail=True))
    with pytest.raises(RuntimeError):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    parent = next((batch_runtime / "outputs/costorm-runs").iterdir())
    manifest = json.loads((parent / "batch.json").read_text())
    manifest["chain_deadline_at"] = "2000-01-01T00:00:00+00:00"
    (parent / "batch.json").write_text(json.dumps(manifest))
    with pytest.raises(TimeoutError, match="deadline has passed"):
        run_batch.main(["--model", "fixture/model", "--continue-batch", str(parent)])
    assert len(commands) == 1


def test_continuation_rejects_unknown_expenditure_from_started_child(batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands, fail=True))
    with pytest.raises(RuntimeError):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    parent = next((batch_runtime / "outputs/costorm-runs").iterdir())
    manifest = json.loads((parent / "batch.json").read_text())
    manifest["passes"][0].update(status="started", api_attempts=None)
    (parent / "batch.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="attempt|expenditure"):
        run_batch.main(["--model", "fixture/model", "--continue-batch", str(parent)])
    assert len(commands) == 1


def test_timeout_reconciles_child_attempts_after_cleanup(batch_runtime, monkeypatch):
    children = []

    class Process:
        pid = 987654321

        def __init__(self, command, **kwargs):
            self.output = Path(command[command.index("--output-dir") + 1])
            self.output.mkdir()
            self.waits = 0
            children.append(self)

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("fixture", timeout)
            return 1

        def poll(self):
            return None

    def terminate(pid, sig):
        assert pid == Process.pid
        (children[0].output / "run.json").write_text(json.dumps({
            "status": "cancelled", "api_attempts": {"generation": 7, "search": 2},
        }))

    monkeypatch.setattr(run_batch.subprocess, "Popen", Process)
    monkeypatch.setattr(run_batch.os, "killpg", terminate)
    with pytest.raises(subprocess.TimeoutExpired):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    output = next((batch_runtime / "outputs/costorm-runs").iterdir())
    batch = json.loads((output / "batch.json").read_text())
    assert batch["execution_status"] == "failed"
    assert batch["passes"][0]["api_attempts"] == {"generation": 7, "search": 2}
    assert batch["cumulative_api_attempts"] == {"generation": 7, "search": 2}


def test_abnormal_exit_uses_durable_journal_and_terminal_status(batch_runtime, monkeypatch):
    commands = []

    class Process:
        pid = 987654321

        def __init__(self, command, **kwargs):
            commands.append(command)
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            (output / "run.json").write_text(json.dumps({"status": "started"}))
            (output / "api-calls.json").write_text(json.dumps([
                {"kind": "generation", "status": "completed"},
                {"kind": "generation", "status": "started"},
                {"kind": "search", "status": "completed"},
            ]))

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(run_batch.subprocess, "Popen", Process)
    with pytest.raises(RuntimeError):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    output = next((batch_runtime / "outputs/costorm-runs").iterdir())
    batch = json.loads((output / "batch.json").read_text())
    assert batch["passes"][0]["status"] == "failed"
    assert batch["cumulative_api_attempts"] == {"generation": 2, "search": 1}
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands))
    run_batch.main(["--model", "fixture/model", "--continue-batch", str(output)])
    continued = batch_runtime / json.loads((output / "continuation.json").read_text())["batch"]
    assert json.loads((continued / "batch.json").read_text())["previous_api_attempts"] == {"generation": 2, "search": 1}


def test_deadline_expiring_during_setup_cannot_launch_child(batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands, fail=True))
    with pytest.raises(RuntimeError):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    parent = next((batch_runtime / "outputs/costorm-runs").iterdir())
    base = datetime.now(timezone.utc)
    manifest = json.loads((parent / "batch.json").read_text())
    manifest["chain_deadline_at"] = (base + timedelta(seconds=20)).isoformat()
    (parent / "batch.json").write_text(json.dumps(manifest))
    clock = {"elapsed": 0}

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return base + timedelta(seconds=clock["elapsed"])

    copyfile = shutil.copyfile

    def delayed_copy(source, target):
        result = copyfile(source, target)
        clock["elapsed"] = 30
        return result

    monkeypatch.setattr(run_batch, "datetime", Clock)
    monkeypatch.setattr(run_batch.time, "monotonic", lambda: clock["elapsed"])
    monkeypatch.setattr(run_batch.shutil, "copyfile", delayed_copy)
    with pytest.raises(TimeoutError):
        run_batch.main(["--model", "fixture/model", "--continue-batch", str(parent)])
    assert len(commands) == 1


def test_quality_study_uses_its_own_seven_topics_and_brief(batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands))
    run_batch.main(["--model", "fixture/model", "--variant", "test-variant", "--study", "quality", "--wall-seconds", "14400"])
    root = next((batch_runtime / "outputs/costorm-runs").iterdir())
    batch = json.loads((root / "batch.json").read_text())
    assert batch["study"] == "quality"
    assert batch["variant"] == "test-variant"
    assert all(c[c.index("--model") + 1] == "fixture/model" and c[c.index("--variant") + 1] == "test-variant" for c in commands)
    assert batch["execution_status"] == "completed"
    assert len(commands) == 7
    assert [p["id"] for p in batch["passes"]] == [
        "00-overview", "01-ripeness-ground-truth", "02-damage-decay", "03-sampling-capture",
        "04-simulation", "05-detection", "06-validation",
    ]
    assert all(Path(c[c.index("--brief-file") + 1]).name == "brief.md" for c in commands)
    assert "ripeness" in (root / "inputs/brief.md").read_text().lower()
    assert not (root / "inputs/citrus-trees-brief.md").exists()
    assert len(list((root / "inputs").iterdir())) == 8
    assert batch["maximum_client_generation_attempts"] == 820
    assert batch["maximum_client_search_attempts"] == 270


def test_explicit_time_extension_preserves_api_expenditure(batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands, fail=True))
    with pytest.raises(RuntimeError):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    parent = next((batch_runtime / "outputs/costorm-runs").iterdir())
    manifest = json.loads((parent / "batch.json").read_text())
    old_deadline = datetime.now(timezone.utc) - timedelta(seconds=60)
    manifest["chain_deadline_at"] = old_deadline.isoformat()
    (parent / "batch.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands))
    run_batch.main(["--model", "fixture/model", "--continue-batch", str(parent), "--extend-deadline-seconds", "3600"])
    child = batch_runtime / json.loads((parent / "continuation.json").read_text())["batch"]
    batch = json.loads((child / "batch.json").read_text())
    assert batch["explicit_deadline_extension_seconds"] == 3600
    assert datetime.fromisoformat(batch["chain_deadline_at"]) == old_deadline + timedelta(seconds=3600)
    assert batch["previous_api_attempts"] == {"generation": 1, "search": 1}
    assert batch["maximum_client_generation_attempts"] == 819


@pytest.mark.parametrize("counts", [None, {}, {"generation": -1, "search": 0}, {"generation": True, "search": 1}])
def test_missing_or_invalid_attempt_counts_are_not_zero(counts):
    with pytest.raises(ValueError):
        run_batch.attempts([{"status": "failed", "api_attempts": counts}])


def test_abnormal_exit_without_accounting_is_explicitly_unknown(batch_runtime, monkeypatch):
    class Process:
        pid = 987654321

        def __init__(self, command, **kwargs):
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            (output / "run.json").write_text(json.dumps({"status": "started"}))

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(run_batch.subprocess, "Popen", Process)
    with pytest.raises(ValueError):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    output = next((batch_runtime / "outputs/costorm-runs").iterdir())
    batch = json.loads((output / "batch.json").read_text())
    assert batch["execution_status"] == "failed"
    assert batch["passes"][0]["status"] == "failed"
    assert batch["cumulative_api_attempts"] is None
    assert "unknown" in batch["accounting_status"]


def test_dead_leader_does_not_discard_owned_process_group(batch_runtime, monkeypatch):
    signals = []

    class Process:
        pid = 987654321

        def __init__(self, command, **kwargs):
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            (output / "run.json").write_text(json.dumps({"status": "started"}))
            (output / "api-calls.json").write_text("[]")

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(run_batch.subprocess, "Popen", Process)
    monkeypatch.setattr(run_batch.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    with pytest.raises(RuntimeError):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    assert (Process.pid, run_batch.signal.SIGTERM) in signals
    assert (Process.pid, run_batch.signal.SIGKILL) in signals


def test_disappearing_group_cannot_mask_timeout_or_terminal_publication(batch_runtime, monkeypatch):
    class Process:
        pid = 987654321

        def __init__(self, command, **kwargs):
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            (output / "run.json").write_text(json.dumps({"status": "cancelled", "api_attempts": {"generation": 7, "search": 2}}))

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("fixture", timeout)

        def poll(self):
            return None

    def gone(*args):
        raise ProcessLookupError("owned group already exited")

    monkeypatch.setattr(run_batch.subprocess, "Popen", Process)
    monkeypatch.setattr(run_batch.os, "killpg", gone)
    with pytest.raises(subprocess.TimeoutExpired):
        run_batch.main(["--model", "fixture/model", "--study", "trees"])
    output = next((batch_runtime / "outputs/costorm-runs").iterdir())
    batch = json.loads((output / "batch.json").read_text())
    assert batch["execution_status"] == "failed"
    assert batch["error_type"] == "TimeoutExpired"
    assert batch["cumulative_api_attempts"] == {"generation": 7, "search": 2}


def test_deadline_is_rechecked_after_pass_publication(batch_runtime, monkeypatch):
    commands = []
    base = datetime.now(timezone.utc)
    clock = {"elapsed": 0}

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return base + timedelta(seconds=clock["elapsed"])

    publish = run_batch.write_json

    def delayed_publish(path, data):
        publish(path, data)
        if data.get("schema") == "opencode-costorm-batch/1" and any(p["status"] == "running" for p in data["passes"]):
            clock["elapsed"] = 2

    monkeypatch.setattr(run_batch, "datetime", Clock)
    monkeypatch.setattr(run_batch.time, "monotonic", lambda: clock["elapsed"])
    monkeypatch.setattr(run_batch, "write_json", delayed_publish)
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands))
    with pytest.raises(TimeoutError):
        run_batch.main(["--model", "fixture/model", "--study", "trees", "--wall-seconds", "1"])
    assert commands == []


@pytest.mark.parametrize("args", [[], ["--study", "trees"], ["--model", "fixture/model"]])
def test_new_batch_requires_explicit_model_and_example(args, batch_runtime, monkeypatch):
    commands = []
    monkeypatch.setattr(run_batch.subprocess, "Popen", fake_process_factory(commands))
    with pytest.raises(SystemExit):
        run_batch.main(args)
    assert commands == []
    assert not (batch_runtime / "outputs").exists()
