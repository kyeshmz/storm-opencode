"""Run an optional, finite citrus example batch with Co-STORM."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from run_costorm import HERE, REPO, positive, write_json


STUDIES = {
    "trees": {
        "directory": "topics", "overview": "citrus-trees.txt", "brief": "citrus-trees-brief.md",
        "slug": "high-fidelity-citrus", "title": "High-fidelity citrus trees",
    },
    "quality": {
        "directory": "topics/citrus-quality", "overview": "overview.txt", "brief": "brief.md",
        "slug": "citrus-quality", "title": "Citrus ripeness, damage, simulation and detection",
    },
}


def now():
    return datetime.now(timezone.utc).isoformat()


def interrupted(signum, frame):
    raise KeyboardInterrupt


def attempts(passes):
    total = {"generation": 0, "search": 0}
    for entry in passes:
        counts = entry.get("api_attempts")
        if counts is None and entry["status"] == "pending":
            continue
        if not isinstance(counts, dict) or any(type(counts.get(k)) is not int or counts[k] < 0 for k in total):
            raise ValueError("Previous attempt counts are missing or invalid; unknown expenditure cannot be continued")
        for kind in total:
            total[kind] += counts[kind]
    return total


def collect_attempts(output, entry):
    directory = output / entry["id"]
    manifest_path = directory / "run.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    counts = manifest.get("api_attempts")
    journal = directory / "api-calls.json"
    if journal.exists():
        events = json.loads(journal.read_text())
        if not isinstance(events, list) or any(
            not isinstance(e, dict) or e.get("kind") not in {"generation", "search"}
            or e.get("status") not in {"started", "completed", "failed"} for e in events
        ):
            raise ValueError("Invalid attempt journal; expenditure is unknown")
        recorded = {kind: sum(e["kind"] == kind for e in events) for kind in ("generation", "search")}
        if counts is not None and counts != recorded:
            raise ValueError("Attempt manifest and durable journal disagree")
        counts = recorded
    entry["api_attempts"] = counts
    return manifest


def terminate_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-batch", type=Path, help="Explicitly restart failed/pending passes in a new directory; preserve completed passes, frozen inputs and original limits")
    parser.add_argument("--study", choices=STUDIES, help="Optional citrus example; required for a new batch, inherited when continuing")
    parser.add_argument("--model", required=True, help="Connected OpenCode providerID/modelID, forwarded to every pass")
    parser.add_argument("--variant", help="Optional variant supported by the selected OpenCode model")
    parser.add_argument("--wall-seconds", type=positive, help="Fresh batch wall budget; default 7200, not allowed with continuation")
    parser.add_argument("--extend-deadline-seconds", type=positive, default=0, help="Explicitly authorized addition to a continuation's absolute deadline; never increases API budgets")
    args = parser.parse_args(argv)
    parent = args.continue_batch.resolve() if args.continue_batch else None
    if not parent and not args.study:
        parser.error("New batches require --study to select an optional citrus example")
    previous = {"generation": 0, "search": 0}
    if parent and args.wall_seconds:
        raise ValueError("Use an explicit deadline extension for continuation, not a new wall budget")
    if not parent and args.extend_deadline_seconds:
        raise ValueError("Deadline extensions require a stopped previous batch")
    deadline = datetime.now(timezone.utc) + timedelta(seconds=args.wall_seconds or 7200)
    previous_manifest = None
    if parent:
        if not parent.is_relative_to(REPO.resolve()):
            raise ValueError("Previous batch must be inside this repository")
        previous_manifest = json.loads((parent / "batch.json").read_text())
        if previous_manifest["execution_status"] not in {"failed", "cancelled"}:
            raise ValueError("Only a stopped failed/cancelled batch can be continued")
        if (parent / "continuation.json").exists():
            raise ValueError("This batch already has a continuation; inspect that run first")
        spent = attempts(previous_manifest["passes"])
        previous = {k: previous_manifest.get("previous_api_attempts", {}).get(k, 0) + spent[k] for k in previous}
        deadline = datetime.fromisoformat(previous_manifest.get("chain_deadline_at") or (
            datetime.fromisoformat(previous_manifest["started_at"]) + timedelta(seconds=7200)
        ).isoformat())
        deadline += timedelta(seconds=args.extend_deadline_seconds)
    study_name = previous_manifest["study"] if parent else args.study
    if args.study and args.study != study_name:
        raise ValueError("Continuation study must match the frozen previous study")
    study = STUDIES[study_name]
    wall_limit = (deadline - datetime.now(timezone.utc)).total_seconds()
    monotonic_deadline = time.monotonic() + wall_limit
    if wall_limit <= 0:
        raise TimeoutError("Original batch wall-clock deadline has passed; no continuation started")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = REPO / "outputs/costorm-runs" / f"{stamp}-{study['slug']}"
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    source_inputs = (parent / "inputs") if parent else (HERE / study["directory"])
    topic_paths = sorted(source_inputs.glob("[0-9][0-9]-*.txt"))
    for path in [source_inputs / study["overview"], source_inputs / study["brief"], *topic_paths]:
        shutil.copyfile(path, inputs / path.name)
    code_files = [HERE / name for name in ("run_batch.py", "run_costorm.py", "opencode_backend.py", "costorm_runner.py", "uv.lock")]
    code_hashes = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files}
    topics = [("00-overview", study["overview"])] + [
        (p.stem, p.name) for p in sorted(inputs.glob("[0-9][0-9]-*.txt"))
    ]
    if len(topics) != 7:
        raise ValueError("Expected exactly one overview and six focused topics")
    if previous_manifest:
        pending = {p["id"] for p in previous_manifest["passes"] if p["status"] != "completed"}
        topics = [(name, topic) for name, topic in topics if name in pending]
        if not topics or {name for name, _ in topics} != pending:
            raise ValueError("Previous unfinished topics do not match the frozen topic inventory")
    generation_limit = min(sum(100 if name == "00-overview" else 120 for name, _ in topics), 820 - previous["generation"])
    search_limit = min(sum(30 if name == "00-overview" else 40 for name, _ in topics), 270 - previous["search"])
    if generation_limit <= 0 or search_limit <= 0:
        raise ValueError("Original batch API budget is exhausted; no continuation started")
    batch = {
        "schema": "opencode-costorm-batch/1",
        "study": study_name,
        "model": args.model,
        "variant": args.variant,
        "execution_status": "running",
        "research_review_status": "unreviewed generated drafts; not verified specifications or detection results",
        "started_at": now(),
        "controller_pid": os.getpid(),
        "code_sha256": code_hashes,
        "concurrency": 1,
        "batch_wall_limit_seconds": wall_limit,
        "chain_deadline_at": deadline.isoformat(),
        "explicit_deadline_extension_seconds": args.extend_deadline_seconds,
        "previous_batch": str(parent.relative_to(REPO)) if parent else None,
        "previous_api_attempts": previous,
        "pass_wall_limit_seconds": 1800,
        "maximum_client_generation_attempts": generation_limit,
        "maximum_client_search_attempts": search_limit,
        "provider_internal_retries": "outside client attempt caps",
        "passes": [{"id": name, "topic_file": topic, "status": "pending"} for name, topic in topics],
    }

    def publish():
        write_json(output / "batch.json", batch)
        rows = "\n".join(
            f"| {p['id']} | {p['status']} | [{p['id']}/]({p['id']}/) |"
            for p in batch["passes"]
        )
        (output / "README.md").write_text(
            f"# {study['title']} Co-STORM research batch\n\n"
            f"Execution: **{batch['execution_status']}**. Review: **unreviewed drafts**.\n\n"
            "Actual Stanford Co-STORM; all six LM roles use the authenticated OpenCode server API. "
            "Local CPU semantic embeddings and server-configured web search; no OpenCode research subagents. "
            "Frozen topic/brief inputs are in `inputs/`. Each pass records commands, sources, state, "
            "a brief snapshot, API attempts and status. Search-provided text is not independent full-Methods verification.\n\n"
            "| Pass | Status | Artifacts |\n|---|---|---|\n" + rows + "\n\n"
            "See [batch.json](batch.json) for exact status, limits and failures. "
            "Execution completion does not establish scientific validity, rights clearance or dataset admission. "
            "Nothing is trained, rendered, admitted, automatically committed or pushed.\n"
            + (f"\nPrevious batch: [preserved reports and failure](../{parent.name}/README.md).\n" if parent else "")
        )

    process = None
    current = None
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        publish()
        if parent:
            with (parent / "continuation.json").open("x") as pointer:
                json.dump({"batch": str(output.relative_to(REPO)), "created_at": now()}, pointer, indent=2)
        print(f"BATCH_STARTED {output}", flush=True)
        for current in batch["passes"]:
            remaining = min(monotonic_deadline - time.monotonic(), (deadline - datetime.now(timezone.utc)).total_seconds())
            if remaining <= 0:
                raise TimeoutError("Batch wall-clock limit reached")
            for path in code_files:
                if hashlib.sha256(path.read_bytes()).hexdigest() != code_hashes[str(path.relative_to(REPO))]:
                    raise RuntimeError(f"Runtime source changed during batch: {path.name}; stopping")
            overview = current["id"] == "00-overview"
            spent = attempts(batch["passes"])
            generation_remaining = generation_limit - spent["generation"]
            search_remaining = search_limit - spent["search"]
            if generation_remaining <= 0 or search_remaining <= 0:
                raise RuntimeError("Original batch API budget exhausted; stopping")
            command = [
                sys.executable, str(HERE / "run_costorm.py"),
                "--model", args.model,
                "--topic-file", str(inputs / current["topic_file"]),
                "--brief-file", str(inputs / study["brief"]),
                "--output-dir", str(output / current["id"]),
                "--experts", "3", "--expert-turns", "1" if overview else "2",
                "--turns", "2" if overview else "4",
                "--max-calls", str(min(100 if overview else 120, generation_remaining)),
                "--max-searches", str(min(30 if overview else 40, search_remaining)),
                "--timeout", "180",
            ]
            if args.variant:
                command += ["--variant", args.variant]
            current.update(status="running", started_at=now(), command=command)
            publish()
            print(f"PASS_STARTED {current['id']}", flush=True)
            with (output / f"{current['id']}.console.log").open("w") as log:
                remaining = min(monotonic_deadline - time.monotonic(), (deadline - datetime.now(timezone.utc)).total_seconds())
                if remaining <= 0:
                    raise TimeoutError("Batch wall-clock deadline reached before dispatch")
                process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                current["worker_pid"] = process.pid
                returncode = process.wait(timeout=min(1800, remaining))
            terminate_group(process)
            process = None
            manifest = collect_attempts(output, current)
            attempts([current])
            current.update(
                status="completed" if returncode == 0 and manifest.get("status") == "completed" else "failed",
                finished_at=now(), returncode=returncode,
            )
            if returncode or current["status"] != "completed":
                raise RuntimeError(f"Pass {current['id']} failed; inspect its console log and run.json. No automatic retry.")
            publish()
            print(f"PASS_COMPLETED {current['id']} {current['api_attempts']}", flush=True)
        batch["execution_status"] = "completed"
    except BaseException as exc:
        batch["execution_status"] = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        batch["error_type"] = type(exc).__name__
        batch["error"] = str(exc)
        if current and current["status"] == "running":
            current.update(status=batch["execution_status"], finished_at=now())
            if "worker_pid" not in current and process is None:
                current["api_attempts"] = {"generation": 0, "search": 0}
        raise
    finally:
        cleanup_error = None
        if process is not None:
            try:
                terminate_group(process)
            except OSError as exc:
                cleanup_error = exc
                batch["execution_status"] = "failed"
                batch["cleanup_error"] = type(exc).__name__
        if current and "worker_pid" in current:
            try:
                collect_attempts(output, current)
            except (ValueError, OSError) as accounting_error:
                current["api_attempts"] = None
                current["accounting_error"] = str(accounting_error)
        batch["finished_at"] = now()
        try:
            spent = attempts(batch["passes"])
            batch["cumulative_api_attempts"] = {k: previous[k] + spent[k] for k in previous}
            batch["accounting_status"] = "known"
        except ValueError:
            batch["cumulative_api_attempts"] = None
            batch["accounting_status"] = "unknown; continuation prohibited"
        publish()
        print(f"BATCH_{batch['execution_status'].upper()} {output}", flush=True)
        if cleanup_error is not None and sys.exc_info()[0] is None:
            raise RuntimeError("Owned process-group cleanup failed; inspect batch.json") from cleanup_error


if __name__ == "__main__":
    main()
