import hashlib
import json

import pytest

from verify_run import verify


@pytest.fixture
def completed(tmp_path):
    brief = "Test instructions"
    digest = hashlib.sha256(brief.encode()).hexdigest()
    files = {
        "run.json": {"status": "completed", "fixture_only": False, "api_attempts": {"generation": 1, "search": 1}, "usage": None, "cost": None, "research_brief": {"sha256": digest}},
        "api-calls.json": [{"kind": "generation", "role": "qa", "status": "completed"}, {"kind": "search", "status": "completed"}],
        "log.json": {"stage": {"lm_history": [{"backend": "opencode-server-api", "research_brief_sha256": digest}]}},
        "sources.json": [{"url": "https://source.test"}],
        "state.json": {"fixture": "serialized"},
    }
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value))
    (tmp_path / "research-brief.md").write_text(brief)
    (tmp_path / "report.md").write_text("# Report\nClaim.[1]\n\n## Retrieved references\n\n- [1] Source — https://source.test\n")
    return tmp_path


def test_verifier_checks_real_artifact_contract(completed):
    result = verify(completed)
    assert result["artifact_contract"] == "passed"
    assert result["api_attempts"] == {"generation": 1, "search": 1}
    assert result["unique_cited_urls"] == 1
    assert "not performed" in result["scientific_review"]


def test_verifier_rejects_brief_mismatch(completed):
    (completed / "research-brief.md").write_text("different instructions")
    with pytest.raises(ValueError, match="hashes"):
        verify(completed)


def test_verifier_rejects_unresolved_citations(completed):
    report = completed / "report.md"
    report.write_text(report.read_text().replace("Claim.[1]", "Claim.[2]"))
    with pytest.raises(ValueError, match="citation"):
        verify(completed)


def test_verifier_requires_explicit_fixture_opt_in(completed):
    path = completed / "run.json"
    data = json.loads(path.read_text())
    data["fixture_only"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Fixture"):
        verify(completed)
    assert verify(completed, allow_fixture=True)["fixture_only"]


def test_verifier_rejects_accounting_disagreement(completed):
    path = completed / "run.json"
    data = json.loads(path.read_text())
    data["api_attempts"]["generation"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="attempts"):
        verify(completed)
