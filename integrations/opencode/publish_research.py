"""Archive completed Co-STORM drafts and observed batch histories without requests."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import verify_run


REPO = Path(__file__).resolve().parents[2]
SCHEMA = "opencode-costorm-research-snapshot/1"
SNAPSHOT_SCHEMAS = {SCHEMA, "vision-costorm-research-snapshot/1"}
BATCH_SCHEMAS = {"opencode-costorm-batch/1", "vision-costorm-batch/1"}
STATUS = "unreviewed-generated-drafts"
REVIEW = "not performed; citation resolution is not claim verification"
CAVEATS = "No primary-source validity, rights clearance, dataset admission, calibrated simulation or detection transfer is established."
ROOT_FILES = ("batch.json", "continuation.json", "review-status.json", "recovery-review.json")
PASS_FILES = ("run.json", "api-calls.json", "sources.json", "research-brief.md")


def _path(root, value):
    value = Path(value)
    if ".." in value.parts:
        raise ValueError("Path traversal is forbidden")
    path = value if value.is_absolute() else root / value
    if not path.is_relative_to(root):
        raise ValueError("Path escapes its artifact root")
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f"Symlink is forbidden: {part}")
        if part == root:
            break
    return path


def _name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"Unsafe archive name: {value}")
    return value


def _files(root):
    result = []
    for path in sorted(root.iterdir()):
        path = _path(root, path)
        if path.is_dir():
            result.extend(_files(path))
        elif path.is_file():
            result.append(path)
        else:
            raise ValueError(f"Non-regular archive entry: {path}")
    return result


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy(source, target):
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Expected a regular source file: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(source.read_bytes())


def _read(path):
    return json.loads(path.read_bytes())


def _input_names(directory, study):
    paths = [_path(directory, p) for p in directory.iterdir()]
    if any(not p.is_file() for p in paths):
        raise ValueError("Unexpected frozen input; only study topics and brief may be published")
    names = {p.name for p in paths}
    overview = "citrus-trees.txt" if study == "trees" else "overview.txt"
    brief = "citrus-trees-brief.md" if study == "trees" else "brief.md"
    numbered = sorted(n for n in names if re.fullmatch(r"[0-9][0-9]-[a-z0-9-]+\.txt", n))
    if names - {overview, brief, *numbered}:
        raise ValueError("Unexpected frozen input; only study topics and brief may be published")
    if overview not in names or brief not in names or len(numbered) != 6 or {n[:2] for n in numbered} != {f"{i:02}" for i in range(1, 7)}:
        raise ValueError("Expected seven frozen topic slots and their study brief")
    return overview, numbered


def _inventory(root, histories):
    studies = {}
    for history in histories:
        directory = _path(root, history["directory"])
        batch = _read(directory / "batch.json")
        study = batch.get("study", "trees")
        if batch.get("schema") not in BATCH_SCHEMAS or study not in ("trees", "quality"):
            raise ValueError("Unsupported batch schema or study")
        overview, numbered = _input_names(directory / "inputs", study)
        expected = {"00-overview": overview, **{Path(n).stem: n for n in numbered}}
        current = studies.setdefault(study, {"expected_passes": expected, "completed_passes": {}, "missing_passes": {}, "observations": {}})
        if current["expected_passes"] != expected:
            raise ValueError("Frozen topic inventories disagree within a study")
        seen = set()
        for entry in batch["passes"]:
            identifier = entry["id"]
            if identifier in seen or identifier not in expected or entry["topic_file"] != expected[identifier]:
                raise ValueError("Batch pass does not match frozen topic inventory")
            seen.add(identifier)
            status = entry["status"]
            if status not in ("pending", "running", "completed", "failed", "cancelled"):
                raise ValueError("Unknown pass status")
            observation = {"history": history["directory"], "status": status}
            current["observations"].setdefault(identifier, []).append(observation)
            if status == "completed":
                if identifier in current["completed_passes"]:
                    raise ValueError(f"Ambiguous duplicate completed pass: {study}/{identifier}")
                current["completed_passes"][identifier] = {
                    "directory": f"{study}/{identifier}", "history": history["directory"],
                    "source_run": f"{history['source_batch']}/{identifier}",
                }
    for current in studies.values():
        current["missing_passes"] = {p: current["observations"].get(p, []) for p in current["expected_passes"] if p not in current["completed_passes"]}
        del current["observations"]
        current["execution_status"] = "partial" if current["missing_passes"] else "completed"
        current["scientific_review"] = REVIEW
    return studies


def _archived_report(directory):
    manifest, events, sources = (_read(directory / n) for n in PASS_FILES[:3])
    counts = {kind: sum(e["kind"] == kind for e in events) for kind in ("generation", "search")}
    if manifest["status"] != "completed" or manifest["fixture_only"] is not False:
        raise ValueError("Archived report is not completed non-fixture research")
    if counts != manifest["api_attempts"] or any(e["status"] != "completed" or e["kind"] not in counts for e in events):
        raise ValueError("Archived API attempt counts or statuses disagree")
    if manifest["usage"] is not None or manifest["cost"] is not None:
        raise ValueError("Usage and cost are not measured")
    if _digest(directory / "research-brief.md") != manifest["research_brief"]["sha256"]:
        raise ValueError("Archived saved brief hash disagrees")
    report = (directory / "report.md").read_text()
    cited = set(re.findall(r"\[(-?\d+)\]", report.split("## Retrieved references")[0]))
    references = re.findall(r"^- \[(\d+)\] .*? — (https?://\S+)$", report, re.M)
    urls = {url for _, url in references}
    if not cited or not cited.issubset({i for i, _ in references}):
        raise ValueError("Archived report has unresolved citations")
    if not urls.issubset({s["url"] for s in sources}) or any(".invalid" in url for url in urls):
        raise ValueError("Archived citations do not resolve to source receipts")
    return {"api_attempts": counts, "generation_roles": dict(Counter(e["role"] for e in events if e["kind"] == "generation")),
            "source_receipts": len(sources), "citation_ids": len(references), "unique_cited_urls": len(urls)}


def _readme(manifest):
    lines = ["# Co-STORM research snapshot", "", f"Observed at {manifest['created_at']}.", "",
             "Status: **unreviewed generated drafts**. This is a timestamped observation, not a liveness heartbeat.",
             "Scientific review was not performed. " + CAVEATS,
             "Each published report's original LM backend histories and state were checked at source before publication. Archived bytes are hash-protected; checkpoints and prompt logs are intentionally omitted.", ""]
    for study, current in manifest["studies"].items():
        lines += [f"## {study}", "", f"Execution coverage: {current['execution_status']}. {len(current['completed_passes'])}/7 completed passes.", ""]
        for identifier, entry in current["completed_passes"].items():
            lines.append(f"- [{identifier}]({entry['directory']}/report.md). Unreviewed draft.")
        lines += ["", "Missing stages:"]
        for identifier, observations in current["missing_passes"].items():
            statuses = ", ".join(o["status"] for o in observations) or "not listed in observed batches"
            lines.append(f"- {identifier}. Observed statuses: {statuses}.")
        if not current["missing_passes"]:
            lines.append("- None. Execution completion is not research acceptance.")
        lines.append("")
    lines += ["## Preserved batch histories", ""]
    lines += [f"- [{Path(h['directory']).name}]({h['directory']}/batch.json). Original statuses and frozen inputs retained." for h in manifest["histories"]]
    lines += ["", "See [snapshot.json](snapshot.json) for source provenance, artifact-check evidence and SHA256 hashes.", ""]
    return "\n".join(lines)


def _check(root, manifest):
    if manifest["schema"] not in SNAPSHOT_SCHEMAS or manifest["status"] != STATUS or manifest["scientific_review"] != REVIEW:
        raise ValueError("Unsupported snapshot schema or review status")
    offset = datetime.fromisoformat(manifest["created_at"]).utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ValueError("Snapshot observation needs UTC")
    actual = {str(p.relative_to(root)) for p in _files(root)} - {"snapshot.json"}
    if actual != set(manifest["sha256"]):
        raise ValueError("Unexpected or missing archive files")
    for name, digest in manifest["sha256"].items():
        if _digest(_path(root, name)) != digest:
            raise ValueError(f"Archive hash mismatch: {name}")
    allowed = {"README.md"}
    for history in manifest["histories"]:
        directory = Path(history["directory"])
        source = Path(history["source_batch"])
        if len(directory.parts) != 2 or directory.parts[0] != "histories" or source.is_absolute() or ".." in source.parts:
            raise ValueError("Invalid history provenance")
        _name(directory.name)
        allowed.update(str(directory / n) for n in ROOT_FILES)
        allowed.update(n for n in actual if Path(n).parent == directory / "inputs")
        for entry in _read(_path(root, directory) / "batch.json")["passes"]:
            if entry["status"] in ("failed", "cancelled"):
                allowed.update(str(directory / _name(entry["id"]) / n) for n in PASS_FILES)
    planned = _inventory(root, manifest["histories"])
    if set(planned) != set(manifest["studies"]):
        raise ValueError("Snapshot study mapping disagrees with histories")
    for study, current in planned.items():
        saved = manifest["studies"][study]
        for key in ("expected_passes", "missing_passes", "execution_status", "scientific_review"):
            if current[key] != saved[key]:
                raise ValueError("Snapshot inventory or status disagrees with histories")
        if set(current["completed_passes"]) != set(saved["completed_passes"]):
            raise ValueError("Snapshot completed passes disagree with histories")
        for identifier, expected in current["completed_passes"].items():
            entry = saved["completed_passes"][identifier]
            allowed.update(str(Path(expected["directory"]) / n) for n in (*PASS_FILES, "report.md"))
            if any(entry[k] != v for k, v in expected.items()):
                raise ValueError("Snapshot pass provenance disagrees with histories")
            evidence = entry["source_artifact_check"]
            if evidence["artifact_contract"] != "passed" or evidence["fixture_only"] is not False or evidence["lm_history_entries"] < 1 or evidence["scientific_review"] != REVIEW:
                raise ValueError("Missing original source artifact verification")
            if not Path(evidence["directory"]).as_posix().endswith("/" + entry["source_run"]):
                raise ValueError("Original artifact check provenance disagrees")
            checks = _archived_report(_path(root, entry["directory"]))
            if entry["api_attempts"] != checks["api_attempts"] or any(evidence[k] != v for k, v in checks.items()):
                raise ValueError("Archived report disagrees with source artifact evidence")
            batch = _read(_path(root, entry["history"]) / "batch.json")
            original = next(p for p in batch["passes"] if p["id"] == identifier)
            if original.get("api_attempts") != checks["api_attempts"]:
                raise ValueError("Batch and report API counts disagree")
    if not actual.issubset(allowed) or any(Path(n).name in ("state.json", "log.json") or n.endswith((".console.log", ".partial")) for n in actual):
        raise ValueError("Unexpected or excluded archive artifacts")
    readme = (root / "README.md").read_text()
    if readme != _readme(manifest):
        raise ValueError("README inventory disagrees with snapshot")
    for link in re.findall(r"\]\(([^)]+)\)", readme):
        if link != "snapshot.json" and not _path(root, link).is_file():
            raise ValueError("README link does not resolve inside archive")


def _publish(runs, output):
    if output.exists():
        raise ValueError("Output must be NEW; never overwrite a snapshot")
    if output.is_relative_to(runs) or runs.is_relative_to(output):
        raise ValueError("Source and output roots must be distinct and not nested")
    observed = []
    for directory in sorted(runs.iterdir()):
        directory = _path(runs, directory)
        if not directory.is_dir():
            continue
        source = _path(directory, "batch.json")
        if not source.exists():
            continue
        if not source.is_file():
            raise ValueError("Batch manifest must be a regular file")
        raw = source.read_bytes()
        batch = json.loads(raw)
        if batch.get("schema") in BATCH_SCHEMAS and batch.get("study", "trees") in ("trees", "quality"):
            observed.append((directory, raw, batch))
    if not observed:
        raise ValueError("No supported batch histories found")
    output.mkdir(parents=True)
    manifest = {"schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(), "status": STATUS,
                "scientific_review": REVIEW, "histories": [], "studies": {}}
    for directory, raw, batch in observed:
        destination = output / "histories" / _name(directory.name)
        destination.mkdir(parents=True)
        (destination / "batch.json").write_bytes(raw)
        manifest["histories"].append({"directory": str(destination.relative_to(output)), "source_batch": str(directory.relative_to(REPO))})
        for name in ROOT_FILES[1:]:
            source = _path(directory, name)
            if source.exists():
                _copy(source, destination / name)
        (destination / "inputs").mkdir()
        inputs = _path(directory, "inputs")
        _input_names(inputs, batch.get("study", "trees"))
        for source in sorted(inputs.iterdir()):
            source = _path(directory, source)
            if source.is_file() and source.name not in ("state.json", "log.json") and not source.name.endswith((".console.log", ".partial")):
                _copy(source, destination / "inputs" / source.name)
        for entry in batch["passes"]:
            if entry["status"] in ("failed", "cancelled"):
                for name in PASS_FILES:
                    source = _path(directory, Path(_name(entry["id"])) / name)
                    if source.exists():
                        _copy(source, destination / entry["id"] / name)
    manifest["studies"] = _inventory(output, manifest["histories"])
    for current in manifest["studies"].values():
        for entry in current["completed_passes"].values():
            source = _path(REPO, entry["source_run"])
            for name in (*PASS_FILES, "report.md", "state.json", "log.json"):
                path = _path(source, name)
                if not path.is_file():
                    raise ValueError(f"Missing completed source artifact: {path}")
            evidence = verify_run.verify(source)
            entry.update(source_artifact_check=evidence, api_attempts=evidence["api_attempts"])
            for name in (*PASS_FILES, "report.md"):
                _copy(_path(source, name), output / entry["directory"] / name)
    (output / "README.md").write_text(_readme(manifest))
    manifest["sha256"] = {str(p.relative_to(output)): _digest(p) for p in _files(output)}
    _check(output, manifest)
    with (output / "snapshot.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--check", type=Path, metavar="SNAPSHOT")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/costorm-runs"))
    args = parser.parse_args(argv)
    if args.check:
        candidate = args.check if args.check.is_absolute() else REPO / args.check
        root = _path(Path(candidate.anchor), candidate)
        manifest = _read(_path(root, "snapshot.json"))
        _check(root, manifest)
    else:
        root = _path(REPO, args.output_dir)
        manifest = _publish(_path(REPO, args.runs_dir), root)
    result = {"directory": str(root), "schema": manifest["schema"], "status": STATUS,
              "completed_passes": {s: len(v["completed_passes"]) for s, v in manifest["studies"].items()},
              "scientific_review": REVIEW, "caveats": CAVEATS, "artifact_contract": "passed"}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
