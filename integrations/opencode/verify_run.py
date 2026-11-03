"""Check completed Co-STORM artifacts without making model or search requests."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def verify(directory, *, allow_fixture=False):
    def read(name):
        return json.loads((directory / name).read_text())

    manifest = read("run.json")
    if manifest["status"] != "completed":
        raise ValueError("Run is not completed")
    if manifest["fixture_only"] and not allow_fixture:
        raise ValueError("Fixture output is not research; pass --allow-fixture for software proof")
    events = read("api-calls.json")
    counts = {kind: sum(e["kind"] == kind for e in events) for kind in ("generation", "search")}
    if counts != manifest["api_attempts"] or any(e["status"] != "completed" for e in events):
        raise ValueError("Completed run has inconsistent or failed API attempts")
    if manifest["usage"] is not None or manifest["cost"] is not None:
        raise ValueError("Text endpoint cannot establish measured token usage or cost")
    log = read("log.json")
    history = [entry for stage in log.values() for entry in stage.get("lm_history", [])]
    if not history or any(e.get("backend") != "opencode-server-api" for e in history):
        raise ValueError("LM histories do not establish the OpenCode backend")
    brief = manifest.get("research_brief")
    if not manifest["fixture_only"]:
        digest = hashlib.sha256((directory / "research-brief.md").read_bytes()).hexdigest()
        if not brief or digest != brief["sha256"] or any(e.get("research_brief_sha256") != digest for e in history):
            raise ValueError("Saved brief, manifest and LM history hashes disagree")
    report = (directory / "report.md").read_text()
    body = report.split("## Retrieved references")[0]
    cited = set(re.findall(r"\[(-?\d+)\]", body))
    references = re.findall(r"^- \[(\d+)\] .*? — (https?://\S+)$", report, re.M)
    if not cited or not cited.issubset({i for i, url in references}):
        raise ValueError("Report has no citations or unresolved numeric citations")
    sources = read("sources.json")
    urls = {url for i, url in references}
    if not urls.issubset({s["url"] for s in sources}):
        raise ValueError("Report references are absent from source receipts")
    if not manifest["fixture_only"] and any(".invalid" in url for url in urls):
        raise ValueError("Normal research references include fixture URLs")
    state = read("state.json")
    if not isinstance(state, dict) or not state:
        raise ValueError("Missing serialized Co-STORM state")
    return {
        "directory": str(directory),
        "artifact_contract": "passed",
        "fixture_only": manifest["fixture_only"],
        "api_attempts": counts,
        "generation_roles": dict(Counter(e["role"] for e in events if e["kind"] == "generation")),
        "lm_history_entries": len(history),
        "source_receipts": len(sources),
        "citation_ids": len(references),
        "unique_cited_urls": len(urls),
        "scientific_review": "not performed; citation resolution is not claim verification",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--allow-fixture", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.directory, allow_fixture=args.allow_fixture), indent=2))


if __name__ == "__main__":
    main()
