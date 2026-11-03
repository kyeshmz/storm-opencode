import json
import hashlib
from types import SimpleNamespace

import pytest

import costorm_runner
import run_costorm
from opencode_backend import OpenCodeError


@pytest.fixture
def runner(monkeypatch, tmp_path):
    monkeypatch.setattr(run_costorm, "REPO", tmp_path)
    monkeypatch.setattr(costorm_runner, "LocalEncoder", lambda *a, **kw: SimpleNamespace(name="test-local"))
    logger = SimpleNamespace(dump_logging_and_reset=lambda **kw: {"stage": "fixture"})
    runner = SimpleNamespace(
        warm_start=lambda: None,
        warmstart_conv_archive=["background", "expert"],
        discourse_manager=SimpleNamespace(experts=["expert"]),
        step=lambda: SimpleNamespace(role="Moderator"),
        knowledge_base=SimpleNamespace(
            reorganize=lambda: None,
            info_uuid_to_info_dict={1: SimpleNamespace(title="Fixture", url="https://fixture.invalid")},
        ),
        generate_report=lambda: "# Fixture\nTest statement.[1]",
        to_dict=lambda: {"state": "fixture"},
        logging_wrapper=logger,
    )
    monkeypatch.setattr(costorm_runner, "build_runner", lambda *a, **kw: runner)
    return runner


def arguments(tmp_path):
    return ["--model", "fixture/model", "--smoke", "--experts", "1", "--turns", "1", "--opencode", "/usr/bin/true", "--output-dir", str(tmp_path / "run")]


def test_complete_cli_publishes_all_artifacts(runner, tmp_path):
    assert run_costorm.main(arguments(tmp_path)) == 0
    output = tmp_path / "run"
    assert {p.name for p in output.iterdir()} == {
        "run.json", "report.md", "state.json", "log.json", "api-calls.json", "sources.json"
    }
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["schema"] == "opencode-costorm-run/1"
    assert manifest["model"] == "fixture/model"
    assert manifest["variant"] is None
    assert manifest["status"] == "completed"
    assert manifest["fixture_only"]
    assert manifest["usage"] is None
    assert manifest["cost"] is None
    assert "INTEGRATION SMOKE TEST" in (output / "report.md").read_text()


@pytest.mark.parametrize("exception, status", [(OpenCodeError("broken"), "failed"), (KeyboardInterrupt(), "cancelled")])
def test_cli_keeps_failure_and_partial_state(runner, tmp_path, exception, status):
    def fail():
        raise exception
    runner.step = fail
    with pytest.raises(type(exception)):
        run_costorm.main(arguments(tmp_path))
    output = tmp_path / "run"
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == status
    assert (output / "state.json").is_file()
    assert not (output / "report.md").exists()


def test_missing_expert_worker_fails_run(runner, tmp_path):
    runner.warmstart_conv_archive = ["background"]
    with pytest.raises(OpenCodeError, match="expert worker"):
        run_costorm.main(arguments(tmp_path))
    assert json.loads((tmp_path / "run/run.json").read_text())["status"] == "failed"


def test_existing_output_never_overwritten(runner, tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    sentinel = output / "sentinel"
    sentinel.write_text("user work")
    with pytest.raises(FileExistsError):
        run_costorm.main(arguments(tmp_path))
    assert sentinel.read_text() == "user work"
    assert list(output.iterdir()) == [sentinel]


def test_output_cannot_escape_repo(runner, tmp_path):
    with pytest.raises(ValueError, match="inside this repository"):
        run_costorm.main(["--model", "fixture/model", "--output-dir", str(tmp_path.parent / "outside")])


def test_uncited_report_cannot_be_marked_complete(runner, tmp_path):
    runner.generate_report = lambda: "Ungrounded text."
    with pytest.raises(OpenCodeError, match="no cited report"):
        run_costorm.main(arguments(tmp_path))
    assert json.loads((tmp_path / "run/run.json").read_text())["status"] == "failed"


def test_normal_run_keeps_topic_separate_and_snapshots_brief(runner, monkeypatch, tmp_path):
    topic_file = tmp_path / "topic.txt"
    brief_file = tmp_path / "brief.md"
    topic_file.write_text("Rainwater collection\n")
    brief_file.write_text("# Comparison brief\nCompare costs and maintenance requirements.\n")
    captured = {}
    def build(*args, **kwargs):
        captured.update(kwargs)
        return runner
    monkeypatch.setattr(costorm_runner, "build_runner", build)
    args = arguments(tmp_path)
    args.remove("--smoke")
    args += ["--topic-file", str(topic_file), "--brief-file", str(brief_file)]
    assert run_costorm.main(args) == 0
    brief = brief_file.read_text().strip()
    assert captured["topic"] == "Rainwater collection"
    assert captured["research_brief"] == brief
    output = tmp_path / "run"
    assert (output / "research-brief.md").read_text() == brief
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["topic"] == captured["topic"]
    assert manifest["research_brief"]["sha256"] == hashlib.sha256(brief.encode()).hexdigest()
    assert not manifest["fixture_only"]


def test_smoke_never_reads_or_injects_research_brief(runner, monkeypatch, tmp_path):
    captured = {}
    def build(*args, **kwargs):
        captured.update(kwargs)
        return runner
    monkeypatch.setattr(costorm_runner, "build_runner", build)
    args = arguments(tmp_path) + ["--brief-file", str(tmp_path / "does-not-exist.md")]
    assert run_costorm.main(args) == 0
    assert captured["research_brief"] == ""
    assert not (tmp_path / "run/research-brief.md").exists()
    assert json.loads((tmp_path / "run/run.json").read_text())["research_brief"] is None


def test_empty_research_brief_fails_before_run_creation(runner, tmp_path):
    brief_file = tmp_path / "empty.md"
    brief_file.write_text("\n")
    args = arguments(tmp_path)
    args.remove("--smoke")
    args += ["--brief-file", str(brief_file)]
    with pytest.raises(ValueError, match="brief file is empty"):
        run_costorm.main(args)
    assert not (tmp_path / "run").exists()


def test_cli_requires_explicit_model():
    with pytest.raises(SystemExit):
        run_costorm.parse_args([])


def test_cli_variant_is_optional_and_explicit():
    assert run_costorm.parse_args(["--model", "fixture/model"]).variant is None
    args = run_costorm.parse_args(["--model", "fixture/model", "--variant", "test-variant"])
    assert args.variant == "test-variant"


def test_default_output_is_repository_local(runner, tmp_path):
    args = arguments(tmp_path)
    args = args[:args.index("--output-dir")]
    assert run_costorm.main(args) == 0
    output = next((tmp_path / "outputs/costorm-runs").iterdir())
    assert json.loads((output / "run.json").read_text())["status"] == "completed"
