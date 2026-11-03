import hashlib
import json
from pathlib import Path

import pytest

import publish_research


def write_json(path, value):
    path.write_text(json.dumps(value))


def completed(directory):
    directory.mkdir()
    brief = "Frozen project instructions"
    digest = hashlib.sha256(brief.encode()).hexdigest()
    files = {
        "run.json": {"status": "completed", "fixture_only": False, "api_attempts": {"generation": 1, "search": 1}, "usage": None, "cost": None, "research_brief": {"sha256": digest}},
        "api-calls.json": [{"kind": "generation", "role": "qa", "status": "completed"}, {"kind": "search", "status": "completed"}],
        "log.json": {"stage": {"lm_history": [{"backend": "opencode-server-api", "research_brief_sha256": digest}]}},
        "sources.json": [{"url": "https://source.test", "query": "original query", "content": "original receipt"}],
        "state.json": {"serialized": "upstream state"},
    }
    for name, value in files.items():
        write_json(directory / name, value)
    (directory / "research-brief.md").write_text(brief)
    (directory / "report.md").write_text("# Report\nClaim.[1]\n\n## Retrieved references\n\n- [1] Source — https://source.test\n")


def batch(runs, name, study="trees", *, legacy=False):
    directory = runs / name
    inputs = directory / "inputs"
    inputs.mkdir(parents=True)
    overview = "citrus-trees.txt" if study == "trees" else "overview.txt"
    names = [overview] + [f"{i:02}-topic.txt" for i in range(1, 7)]
    brief = "citrus-trees-brief.md" if study == "trees" else "brief.md"
    for filename in (*names, brief):
        (inputs / filename).write_text(f"Frozen input {filename}")
    passes = [{"id": "00-overview" if i == 0 else Path(n).stem, "topic_file": n, "status": "pending"} for i, n in enumerate(names)]
    passes[0].update(status="completed", api_attempts={"generation": 1, "search": 1})
    passes[1].update(status="failed", api_attempts={"generation": 1, "search": 1})
    passes[2]["status"] = "running"
    value = {"schema": "vision-costorm-batch/1" if legacy else "opencode-costorm-batch/1", "study": study, "execution_status": "running", "passes": passes}
    if legacy:
        del value["study"]
    write_json(directory / "batch.json", value)
    for filename in ("continuation.json", "review-status.json", "recovery-review.json"):
        write_json(directory / filename, {"original": filename, "status": "unreviewed"})
    completed(directory / "00-overview")
    completed(directory / "01-topic")
    failed = directory / "01-topic" / "run.json"
    manifest = json.loads(failed.read_text())
    manifest["status"] = "failed"
    write_json(failed, manifest)
    (directory / "01-topic" / "api-calls.json").write_text('[{"kind":"generation","role":"qa","status":"failed"},{"kind":"search","status":"completed"}]')
    (directory / "01-topic.console.log").write_text("Prompt log must stay local")
    (directory / "scratch.partial").write_text("Partial checkpoint")
    (directory / "cache").mkdir()
    (directory / "cache" / "payload.bin").write_bytes(b"payload")
    return directory


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def repository(tmp_path, monkeypatch):
    monkeypatch.setattr(publish_research, "REPO", tmp_path)
    runs = tmp_path / "outputs/costorm-runs"
    original = batch(runs, "tree-a", legacy=True)
    output = tmp_path / "outputs/research-snapshots/snapshot"
    return tmp_path, runs, original, output


def publish(repository):
    return publish_research.main(["--output-dir", str(repository[3])])


def load(repository):
    return json.loads((repository[3] / "snapshot.json").read_text())


def rehash(repository, relative):
    output = repository[3]
    manifest = load(repository)
    manifest["sha256"][relative] = hashlib.sha256((output / relative).read_bytes()).hexdigest()
    write_json(output / "snapshot.json", manifest)


def test_cli_publishes_portable_unreviewed_snapshot_without_mutating_sources(repository, capsys, monkeypatch):
    root, runs, original, output = repository
    batch(runs, "quality-a", "quality")
    before = hashes(runs)
    result = publish(repository)
    assert result["completed_passes"] == {"quality": 1, "trees": 1}
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "unreviewed-generated-drafts"
    assert "not performed" in summary["scientific_review"]
    assert "dataset admission" in summary["caveats"]
    assert hashes(runs) == before
    manifest = load(repository)
    assert manifest["schema"] == "opencode-costorm-research-snapshot/1"
    assert set(manifest["sha256"]) == set(hashes(output)) - {"snapshot.json"}
    assert len(manifest["histories"]) == 2
    study = manifest["studies"]["trees"]
    assert study["execution_status"] == "partial"
    assert len(study["expected_passes"]) == 7
    assert set(study["missing_passes"]) == {f"{i:02}-topic" for i in range(1, 7)}
    assert study["missing_passes"]["01-topic"][0]["status"] == "failed"
    assert study["missing_passes"]["02-topic"][0]["status"] == "running"
    assert study["missing_passes"]["06-topic"][0]["status"] == "pending"
    entry = study["completed_passes"]["00-overview"]
    assert entry["source_run"] == "outputs/costorm-runs/tree-a/00-overview"
    assert entry["api_attempts"] == {"generation": 1, "search": 1}
    evidence = entry["source_artifact_check"]
    assert evidence["directory"] == str(original / "00-overview")
    assert evidence["artifact_contract"] == "passed"
    assert evidence["lm_history_entries"] == 1
    assert evidence["source_receipts"] == 1
    assert "not performed" in evidence["scientific_review"]
    archived_names = set(hashes(output))
    assert not any(Path(n).name in ("log.json", "state.json") or n.endswith((".console.log", ".partial", ".bin")) for n in archived_names)
    assert not (output / "trees/01-topic/report.md").exists()
    history = output / "histories/tree-a"
    for filename in ("batch.json", "continuation.json", "review-status.json", "recovery-review.json", "01-topic/run.json", "01-topic/api-calls.json", "01-topic/sources.json", "01-topic/research-brief.md"):
        assert (history / filename).read_bytes() == (original / filename).read_bytes()
    assert len(list((history / "inputs").iterdir())) == 8
    readme = (output / "README.md").read_text()
    assert "trees/00-overview/report.md" in readme
    assert "01-topic. Observed statuses: failed" in readme
    assert "costorm-runs" not in readme
    runs.rename(root / "retained-live-inputs")
    monkeypatch.setattr(publish_research.verify_run, "verify", lambda *_: pytest.fail("Archive check must not verify live runs"))
    checked = publish_research.main(["--check", str(output)])
    assert checked["completed_passes"] == result["completed_passes"]


def test_absent_study_is_not_invented_and_custom_runs_root_is_scoped(repository):
    root, _, _, output = repository
    scoped = root / "scoped-runs"
    batch(scoped, "quality-only", "quality")
    result = publish_research.main(["--runs-dir", str(scoped), "--output-dir", str(output)])
    assert result["completed_passes"] == {"quality": 1}
    assert set(load(repository)["studies"]) == {"quality"}


@pytest.mark.parametrize("artifact", ["report.md", "research-brief.md", "api-calls.json"])
def test_check_rejects_hash_corruption(repository, artifact):
    publish(repository)
    path = repository[3] / "trees/00-overview" / artifact
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        publish_research.main(["--check", str(repository[3])])


@pytest.mark.parametrize("case", ["citation", "brief", "event-status", "event-count", "receipt", "readme", "batch-count"])
def test_check_validates_contract_even_with_updated_file_hash(repository, case):
    publish(repository)
    names = {"citation": "trees/00-overview/report.md", "brief": "trees/00-overview/research-brief.md", "event-status": "trees/00-overview/api-calls.json", "event-count": "trees/00-overview/run.json", "receipt": "trees/00-overview/sources.json", "readme": "README.md", "batch-count": "histories/tree-a/batch.json"}
    name = names[case]
    path = repository[3] / name
    if case == "citation":
        path.write_text(path.read_text().replace("Claim.[1]", "Claim.[2]"))
    elif case in ("brief", "readme"):
        path.write_text("Changed bytes [missing](absent.md)")
    else:
        value = json.loads(path.read_text())
        if case == "event-status":
            value[0]["status"] = "failed"
        elif case == "event-count":
            value["api_attempts"]["generation"] = 5
        elif case == "batch-count":
            value["passes"][0]["api_attempts"]["generation"] = 5
        else:
            value[0]["url"] = "https://different.test"
        write_json(path, value)
    rehash(repository, name)
    with pytest.raises(ValueError):
        publish_research.main(["--check", str(repository[3])])


@pytest.mark.parametrize("case", ["missing", "extra", "schema", "mapping", "status"])
def test_check_rejects_inventory_and_schema_changes(repository, case):
    publish(repository)
    output = repository[3]
    if case == "missing":
        (output / "histories/tree-a/01-topic/sources.json").unlink()
    elif case == "extra":
        (output / "unexpected.txt").write_text("Unrecorded")
    else:
        value = load(repository)
        if case == "schema":
            value["schema"] = "other/1"
        elif case == "status":
            value["studies"]["trees"]["execution_status"] = "completed"
        else:
            value["studies"]["trees"]["completed_passes"].clear()
        write_json(output / "snapshot.json", value)
    with pytest.raises(ValueError):
        publish_research.main(["--check", str(output)])


def test_no_overwrite(repository):
    publish(repository)
    before = hashes(repository[3])
    with pytest.raises(ValueError, match="NEW"):
        publish(repository)
    assert hashes(repository[3]) == before


@pytest.mark.parametrize("option,path", [("--output-dir", "../escape"), ("--runs-dir", "../escape"), ("--output-dir", "/outside-repo"), ("--runs-dir", "/outside-repo")])
def test_roots_reject_escape(repository, option, path):
    args = ["--output-dir", str(repository[3])] if option == "--runs-dir" else []
    with pytest.raises(ValueError, match="traversal|escapes"):
        publish_research.main([*args, option, path])
    assert not repository[3].exists()


@pytest.mark.parametrize("case", ["equal", "output-in-source", "source-in-output"])
def test_roots_reject_nesting(repository, case):
    root, runs, _, output = repository
    if case == "equal":
        output = runs
    elif case == "output-in-source":
        output = runs / "snapshot"
    else:
        runs = output / "live"
    with pytest.raises(ValueError, match="NEW|nested"):
        publish_research.main(["--runs-dir", str(runs), "--output-dir", str(output)])


@pytest.mark.parametrize("case", ["batch", "input", "log", "root-metadata", "output-parent", "source-root"])
def test_symlink_boundaries(repository, case):
    root, runs, original, output = repository
    outside = root.parent / f"{root.name}-outside"
    outside.mkdir()
    external = outside / "external.txt"
    external.write_text("Do not read or change")
    if case == "batch":
        (runs / "linked-batch").symlink_to(outside, target_is_directory=True)
    elif case in ("input", "log", "root-metadata"):
        target = {"input": original / "inputs/extra.txt", "log": original / "00-overview/log.json", "root-metadata": original / "review-status.json"}[case]
        if target.exists():
            target.unlink()
        target.symlink_to(external)
    elif case == "output-parent":
        output.parent.symlink_to(outside, target_is_directory=True)
    else:
        alias = root / "alias"
        alias.symlink_to(runs, target_is_directory=True)
        with pytest.raises(ValueError, match="Symlink"):
            publish_research.main(["--runs-dir", str(alias), "--output-dir", str(output)])
        return
    with pytest.raises(ValueError, match="Symlink"):
        publish(repository)
    assert not (output / "snapshot.json").exists()
    assert external.read_text() == "Do not read or change"


@pytest.mark.parametrize("case", ["backend", "state", "brief"])
def test_completed_source_must_pass_original_verifier_before_report_is_copied(repository, case):
    source = repository[2] / "00-overview"
    if case == "backend":
        write_json(source / "log.json", {"stage": {"lm_history": [{"backend": "wrong-backend"}]}})
    elif case == "state":
        write_json(source / "state.json", {})
    else:
        (source / "research-brief.md").write_text("Wrong brief")
    with pytest.raises(ValueError):
        publish(repository)
    assert not (repository[3] / "trees/00-overview/report.md").exists()
    assert not (repository[3] / "snapshot.json").exists()


def test_duplicate_completed_pass_is_ambiguous(repository):
    batch(repository[1], "tree-b")
    with pytest.raises(ValueError, match="duplicate completed"):
        publish(repository)
    assert not (repository[3] / "snapshot.json").exists()


def test_seven_frozen_input_slots_are_required(repository):
    (repository[2] / "inputs/06-topic.txt").unlink()
    with pytest.raises(ValueError, match="seven frozen"):
        publish(repository)
    assert not (repository[3] / "snapshot.json").exists()


def test_manifest_is_captured_once_during_a_live_update(repository, monkeypatch):
    path = repository[2] / "batch.json"
    original = path.read_bytes()
    read_bytes = Path.read_bytes
    reads = []

    def capture(self):
        raw = read_bytes(self)
        if self == path:
            reads.append(self)
            updated = json.loads(raw)
            updated["passes"][2]["status"] = "completed"
            write_json(path, updated)
        return raw

    monkeypatch.setattr(Path, "read_bytes", capture)
    assert publish(repository)["completed_passes"] == {"trees": 1}
    assert reads == [path]
    assert (repository[3] / "histories/tree-a/batch.json").read_bytes() == original
    assert load(repository)["studies"]["trees"]["missing_passes"]["02-topic"][0]["status"] == "running"


def test_continuation_fills_slots_without_rewriting_failed_history(repository):
    directory = batch(repository[1], "tree-continuation")
    value = json.loads((directory / "batch.json").read_text())
    value["passes"] = value["passes"][1:]
    value["passes"][0]["status"] = "completed"
    write_json(directory / "batch.json", value)
    source = directory / "01-topic"
    run = json.loads((source / "run.json").read_text())
    run["status"] = "completed"
    write_json(source / "run.json", run)
    write_json(source / "api-calls.json", [{"kind": "generation", "role": "qa", "status": "completed"}, {"kind": "search", "status": "completed"}])
    assert publish(repository)["completed_passes"] == {"trees": 2}
    study = load(repository)["studies"]["trees"]
    assert "01-topic" not in study["missing_passes"]
    assert study["completed_passes"]["01-topic"]["source_run"].endswith("tree-continuation/01-topic")
    failed = json.loads((repository[3] / "histories/tree-a/01-topic/run.json").read_text())
    assert failed["status"] == "failed"
    publish_research.main(["--check", str(repository[3])])


def test_no_completed_reports_is_valid_partial_observation(repository):
    path = repository[2] / "batch.json"
    value = json.loads(path.read_text())
    for entry in value["passes"]:
        entry["status"] = "pending"
    write_json(path, value)
    assert publish(repository)["completed_passes"] == {"trees": 0}
    assert len(load(repository)["studies"]["trees"]["missing_passes"]) == 7
    assert not list(repository[3].glob("*/00-overview/report.md"))
    publish_research.main(["--check", str(repository[3])])


def test_all_slots_completed_does_not_claim_scientific_acceptance(repository):
    directory = repository[2]
    value = json.loads((directory / "batch.json").read_text())
    for entry in value["passes"]:
        source = directory / entry["id"]
        if not source.exists():
            completed(source)
        entry.update(status="completed", api_attempts={"generation": 1, "search": 1})
        run = json.loads((source / "run.json").read_text())
        run["status"] = "completed"
        write_json(source / "run.json", run)
        write_json(source / "api-calls.json", [{"kind": "generation", "role": "qa", "status": "completed"}, {"kind": "search", "status": "completed"}])
    write_json(directory / "batch.json", value)
    assert publish(repository)["completed_passes"] == {"trees": 7}
    study = load(repository)["studies"]["trees"]
    assert study["execution_status"] == "completed"
    assert study["missing_passes"] == {}
    assert "not performed" in study["scientific_review"]
    assert load(repository)["status"] == "unreviewed-generated-drafts"


def test_excluded_checkpoint_is_rejected_even_if_added_to_hash_map(repository):
    publish(repository)
    name = "trees/00-overview/state.json"
    (repository[3] / name).write_text("{}")
    rehash(repository, name)
    with pytest.raises(ValueError, match="excluded"):
        publish_research.main(["--check", str(repository[3])])


@pytest.mark.parametrize("name", ["snapshot.json", "trees/00-overview/report.md"])
def test_check_rejects_archive_symlinks(repository, name):
    publish(repository)
    target = repository[3] / name
    other = repository[0] / "outside-archive.txt"
    other.write_text(target.read_text())
    target.unlink()
    target.symlink_to(other)
    with pytest.raises(ValueError, match="Symlink"):
        publish_research.main(["--check", str(repository[3])])


@pytest.mark.parametrize("name", [".env", "payload.bin", "unrelated-notes.md"])
def test_unexpected_frozen_input_is_rejected_before_copy(repository, name):
    (repository[2] / "inputs" / name).write_text("Must not be published")
    with pytest.raises(ValueError, match="Unexpected frozen input"):
        publish(repository)
    assert not list(repository[3].rglob(name))


@pytest.mark.parametrize("legacy", [False, True])
def test_external_archive_check_is_read_only_and_does_not_require_live_runs(repository, monkeypatch, legacy):
    publish(repository)
    root, runs, _, output = repository
    manifest = load(repository)
    if legacy:
        manifest["schema"] = "vision-costorm-research-snapshot/1"
        write_json(output / "snapshot.json", manifest)
    external = root.parent / f"{root.name}-archive"
    output.rename(external)
    runs.rename(root / "retained-live-inputs")
    before = hashes(external)
    monkeypatch.setattr(publish_research, "REPO", root / "unrelated-repository")
    monkeypatch.setattr(publish_research.verify_run, "verify", lambda *_: pytest.fail("Archive check must not open live runs"))
    result = publish_research.main(["--check", str(external)])
    assert result["schema"] == manifest["schema"]
    assert result["artifact_contract"] == "passed"
    assert result["completed_passes"] == {"trees": 1}
    assert hashes(external) == before


@pytest.mark.parametrize("escape", ["parent", "absolute", "nested-parent"])
def test_external_archive_hash_paths_cannot_read_outside_artifact_root(repository, monkeypatch, escape):
    publish(repository)
    root, _, _, output = repository
    external = root.parent / f"{root.name}-archive"
    output.rename(external)
    outside = external.parent / f"{root.name}-private.txt"
    outside.write_text("Not part of the artifact")
    manifest = json.loads((external / "snapshot.json").read_text())
    name = {"parent": "../" + outside.name, "absolute": str(outside), "nested-parent": "trees/../../" + outside.name}[escape]
    manifest["sha256"][name] = hashlib.sha256(b"Not part of the artifact").hexdigest()
    write_json(external / "snapshot.json", manifest)
    read_bytes = Path.read_bytes

    def read_inside_only(path):
        assert path.is_relative_to(external), f"Attempted to read outside the artifact: {path}"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_inside_only)
    with pytest.raises(ValueError, match="Unexpected|traversal|escapes"):
        publish_research.main(["--check", str(external)])


def test_external_archive_root_symlink_is_rejected(repository):
    publish(repository)
    root, _, _, output = repository
    external = root.parent / f"{root.name}-archive"
    output.rename(external)
    alias = root.parent / f"{root.name}-alias"
    alias.symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        publish_research.main(["--check", str(alias)])
