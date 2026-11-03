"""Run actual Stanford Co-STORM, using the existing OpenCode server connection."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import re
import sys

from opencode_backend import OpenCodeAPI, OpenCodeError, OpenCodeRetriever


HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
UPSTREAM_COMMIT = "fb951af7744dab086e34962e9bc6fe878e145f83"


class FixtureRetriever:
    def __init__(self):
        self.receipts = json.loads((HERE / "tests/fixtures/smoke-corpus.json").read_text())

    def __call__(self, query_or_queries, exclude_urls=None):
        excluded = set(exclude_urls or [])
        # Upstream mutates snippet lists when normalizing citations.
        return json.loads(json.dumps([r for r in self.receipts if r["url"] not in excluded]))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def save_state(output, runner):
    write_json(output / "state.json", runner.to_dict())
    write_json(output / "log.json", runner.logging_wrapper.dump_logging_and_reset(reset_logging=False))


def cited_report(runner, report, *, smoke):
    cited = set(map(int, re.findall(r"\[(-?\d+)\]", report)))
    references = runner.knowledge_base.info_uuid_to_info_dict
    if not report.strip() or not cited:
        raise OpenCodeError("Co-STORM produced no cited report; run is incomplete")
    if not cited.issubset(references):
        raise OpenCodeError(f"Report contains unresolved citation IDs: {sorted(cited - references.keys())}")
    banner = (
        "> INTEGRATION SMOKE TEST — invented fixture sources, not research.\n\n"
        if smoke else
        "> Co-STORM-generated research draft. Citations require primary-source review; "
        "this is not a verified scientific result.\n\n"
    )
    bibliography = "\n".join(
        f"- [{i}] {references[i].title} — {references[i].url}" for i in sorted(cited)
    )
    return banner + report + "\n\n## Retrieved references\n\n" + bibliography + "\n"


def positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Connected OpenCode providerID/modelID")
    parser.add_argument("--variant", help="Optional variant supported by the selected OpenCode model")
    parser.add_argument("--opencode", help="CLI executable (uses authenticated `opencode api` HTTP transport)")
    parser.add_argument("--server", help="Forward to the CLI's --server; keep the same authenticated connection")
    parser.add_argument("--topic-file", type=Path, default=HERE / "topics/research-topic.txt")
    parser.add_argument("--brief-file", type=Path, default=HERE / "topics/research-brief.md", help="Persistent research instructions for all six roles; ignored in fixture smoke mode")
    parser.add_argument("--output-dir", type=Path, help="New directory inside this repository; never overwrites")
    parser.add_argument("--turns", type=positive, default=2, help="Additional autonomous turns after warm start")
    parser.add_argument("--experts", type=positive, default=3)
    parser.add_argument("--expert-turns", type=positive, default=1)
    parser.add_argument("--max-calls", type=positive, default=100, help="Hard cap on generation attempts, including DSPy retries")
    parser.add_argument("--max-searches", type=positive, default=30)
    parser.add_argument("--timeout", type=float, default=600, help="Per HTTP transport process, seconds; no automatic retries")
    parser.add_argument("--search-provider", help="OpenCode search provider ID; default is the server's configured choice")
    parser.add_argument("--encoder-model", default="sentence-transformers/all-MiniLM-L6-v2", help="Local CPU embedding model; can be a local path")
    parser.add_argument("--smoke", action="store_true", help="Real Co-STORM + real OpenCode LMs, but fixed invented sources and lexical embeddings; not research")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output_dir or REPO / "outputs/costorm-runs" / stamp).resolve()
    if not output.is_relative_to(REPO):
        raise ValueError("Research output must stay inside this repository")
    api = OpenCodeAPI(
        executable=args.opencode,
        server=args.server,
        timeout=args.timeout,
        max_generations=args.max_calls,
        max_searches=args.max_searches,
    )
    topic = (
        "Integration fixture orchard: relate the invented tree geometry, rendering, and evaluation notes. "
        "This is a software smoke test, not real horticultural research."
        if args.smoke else args.topic_file.read_text().strip()
    )
    if not topic:
        raise ValueError("Topic file is empty")
    brief = "" if args.smoke else args.brief_file.read_text().strip()
    if not args.smoke and not brief:
        raise ValueError("Research brief file is empty")
    output.mkdir(parents=True, exist_ok=False)
    api.journal_path = output / "api-calls.json"
    api.publish_events()
    manifest = {
        "schema": "opencode-costorm-run/1",
        "status": "started",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "engine": "Stanford CoStormRunner (inherited orchestration, local encoder injection)",
        "upstream_commit": UPSTREAM_COMMIT,
        "backend": "OpenCode V2 POST /api/experimental/generate/text",
        "api_transport": "opencode api (CLI-managed discovery and authentication)",
        "model": args.model,
        "variant": args.variant,
        "topic": topic,
        "research_brief": {
            "file": "research-brief.md",
            "sha256": hashlib.sha256(brief.encode()).hexdigest(),
        } if brief else None,
        "fixture_only": args.smoke,
        "max_generations": args.max_calls,
        "max_searches": args.max_searches,
        "requested_additional_turns": args.turns,
        "usage": None,
        "cost": None,
        "usage_note": "Text endpoint does not expose tokens/cost; legacy logger zero counters are placeholders, not measurements.",
        "sampling_note": "Endpoint accepts prompt/model only; max_tokens/temperature/top_p are not forwarded or enforced.",
        "research_status": "integration-fixture-only" if args.smoke else "unreviewed-generated-draft",
    }
    runner = None
    retriever = FixtureRetriever() if args.smoke else OpenCodeRetriever(api, provider=args.search_provider)
    try:
        write_json(output / "run.json", manifest)
        if brief:
            (output / "research-brief.md").write_text(brief)
        from costorm_runner import LocalEncoder, build_runner

        manifest["installed_storm_version"] = importlib.metadata.version("knowledge-storm")
        manifest["installed_dspy_version"] = importlib.metadata.version("dspy-ai")
        encoder = LocalEncoder(args.encoder_model, smoke=args.smoke)
        manifest["encoder"] = encoder.name
        runner = build_runner(
            api, model=args.model, variant=args.variant, topic=topic,
            retriever=retriever, encoder=encoder,
            experts=args.experts, turns_per_expert=args.expert_turns,
            research_brief=brief,
        )
        print(f"Running actual Co-STORM; artifacts: {output}", flush=True)
        print("OpenCode controls sampling; tokens/cost unavailable. Calls are serialized and capped.", flush=True)
        runner.warm_start()
        api.check()
        if not runner.warmstart_conv_archive or not runner.discourse_manager.experts:
            raise OpenCodeError("Co-STORM warm start did not produce its conversation and experts")
        expected = 1 + min(args.experts, len(runner.discourse_manager.experts)) * args.expert_turns
        if len(runner.warmstart_conv_archive) != expected:
            raise OpenCodeError("An upstream expert worker did not complete its warm-start turns")
        save_state(output, runner)
        for turn in range(args.turns):
            utterance = runner.step()
            api.check()
            if utterance is None:
                raise OpenCodeError("Co-STORM returned no conversation turn")
            print(f"Turn {turn + 1}: {utterance.role}", flush=True)
            save_state(output, runner)
        runner.knowledge_base.reorganize()
        report = runner.generate_report()
        api.check()
        (output / "report.md").write_text(cited_report(runner, report, smoke=args.smoke))
        save_state(output, runner)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "cancelled" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        manifest["error_type"] = type(exc).__name__
        manifest["error"] = str(exc)
        if runner is not None:
            try:
                save_state(output, runner)
            except Exception as save_error:
                manifest["checkpoint_error"] = type(save_error).__name__
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["api_attempts"] = api.counts
        write_json(output / "api-calls.json", api.events)
        write_json(output / "sources.json", retriever.receipts)
        write_json(output / "run.json", manifest)
    print(f"Completed: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
