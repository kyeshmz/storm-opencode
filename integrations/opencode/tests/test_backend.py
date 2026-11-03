from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from opencode_backend import OpenCodeAPI, OpenCodeError, OpenCodeLM, OpenCodeRetriever


@pytest.fixture
def api():
    return OpenCodeAPI(executable="/usr/bin/true")


def response(data):
    return SimpleNamespace(returncode=0, stdout=json.dumps({"data": data}), stderr="")


def test_uses_stateless_http_api_and_existing_cli_auth(api):
    api.server = "http://localhost:4096"
    with patch("subprocess.run", return_value=response({"text": "answer"})) as run:
        assert api.generate("prompt", {"id": "model", "providerID": "openai"}, role="qa") == "answer"
    argv = run.call_args.args[0]
    assert argv[:6] == ["/usr/bin/true", "--server", "http://localhost:4096", "api", "post", "/api/experimental/generate/text"]
    assert json.loads(argv[-1]) == {"prompt": "prompt", "model": {"id": "model", "providerID": "openai"}}
    assert run.call_args.kwargs["timeout"] == 600
    assert api.events[0]["status"] == "completed"


@pytest.mark.parametrize("bad", ["not json", '{"data": []}', '{"error": "broken"}'])
def test_invalid_responses_fail_sticky(api, bad):
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=bad)) as run:
        with pytest.raises(OpenCodeError):
            api.generate("x", {}, role="qa")
        with pytest.raises(OpenCodeError):
            api.generate("x", {}, role="qa")
    assert run.call_count == 1


@pytest.mark.parametrize("text", ["", "   ", None, 123])
def test_empty_or_non_text_response_is_failure(api, text):
    with patch("subprocess.run", return_value=response({"text": text})):
        with pytest.raises(OpenCodeError):
            api.generate("x", {}, role="qa")
    with pytest.raises(OpenCodeError):
        api.check()


def test_timeout_has_no_automatic_retry(api):
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(["opencode", "private-prompt"], 1)) as run:
        with pytest.raises(OpenCodeError) as error:
            api.generate("x", {}, role="qa")
    assert run.call_count == 1
    assert api.events[0]["status"] == "failed"
    assert "private-prompt" not in str(error.value)
    assert "private-prompt" not in "".join(traceback.format_exception(error.value))


def test_failure_does_not_echo_potential_credentials(api):
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=1, stdout="secret", stderr="secret")):
        with pytest.raises(OpenCodeError) as error:
            api.generate("x", {}, role="qa")
    assert "secret" not in str(error.value)


def test_concurrent_calls_share_hard_budget():
    api = OpenCodeAPI(executable="/usr/bin/true", max_generations=2)
    def call(_):
        try:
            return api.generate("x", {}, role="qa")
        except OpenCodeError:
            return "limited"
    with patch("subprocess.run", return_value=response({"text": "ok"})) as run:
        with ThreadPoolExecutor(max_workers=5) as pool:
            outputs = list(pool.map(call, range(5)))
    assert outputs.count("ok") == 2
    assert run.call_count == 2
    assert api.counts["generation"] == 2


def test_cli_argument_size_limit_fails_before_request(api):
    with patch("subprocess.run") as run:
        with pytest.raises(OpenCodeError, match="120 KB"):
            api.generate("x" * 120_001, {}, role="qa")
    assert not run.called
    with pytest.raises(OpenCodeError):
        api.check()


@pytest.mark.parametrize("kwargs", [{"timeout": 0}, {"timeout": float("inf")}, {"max_generations": 0}, {"max_searches": True}])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        OpenCodeAPI(executable="/usr/bin/true", **kwargs)


def test_dspy_completion_list_stop_and_n(api):
    lm = OpenCodeLM(api, model="openai/test", variant="low", role="qa")
    with patch("subprocess.run", side_effect=[response({"text": "oneSTOPdiscard"}), response({"text": "twoSTOPdiscard"})]) as run:
        assert lm("Question: x\nAnswer:", n=2, stop=["STOP"], temperature=0.7) == ["one", "two"]
    assert run.call_count == 2
    payload = json.loads(run.call_args.args[0][-1])
    assert set(payload) == {"prompt", "model"}
    assert payload["model"] == {"providerID": "openai", "id": "test", "variant": "low"}
    assert payload["prompt"].endswith("Question: x\nAnswer:")
    assert lm.history[0]["usage"] == {}
    assert lm.history[0]["cost"] is None
    assert lm.history[0]["outputs"] == ["one", "two"]


def test_text_chat_messages_preserve_order(api):
    lm = OpenCodeLM(api, model="openai/test", role="qa")
    with patch("subprocess.run", return_value=response({"text": "ok"})):
        lm(messages=[{"role": "system", "content": "instruction"}, {"role": "user", "content": "query"}])
    assert lm.history[0]["prompt"].index("instruction") < lm.history[0]["prompt"].index("query")


def test_brief_reaches_every_completion_without_becoming_the_dspy_field(api):
    brief = "Require matched real-reference measurements; do not invent biological priors."
    lm = OpenCodeLM(api, model="openai/test", role="qa", research_brief=brief)
    with patch("subprocess.run", return_value=response({"text": "answer"})) as run:
        lm("Question: one\nAnswer:")
        lm("Question: two\nAnswer:")
    for call in run.call_args_list:
        payload = json.loads(call.args[0][-1])
        assert brief in payload["prompt"]
        assert "output format take precedence" in payload["prompt"]
        assert set(payload) == {"prompt", "model"}
    assert lm.history[0]["prompt"] == "Question: one\nAnswer:"
    assert lm.history[0]["research_brief_sha256"] == hashlib.sha256(brief.encode()).hexdigest()
    assert json.loads(run.call_args_list[-1].args[0][-1])["prompt"].endswith("Question: two\nAnswer:")


@pytest.mark.parametrize("kwargs", [{"n": 0}, {"n": True}, {"return_sorted": True}, {"stop": [""]}, {"messages": [{"role": "tool", "content": "x"}]}])
def test_unsupported_inputs_fail_before_model(api, kwargs):
    lm = OpenCodeLM(api, model="openai/test", role="qa")
    with pytest.raises(ValueError):
        lm(**kwargs) if "messages" in kwargs else lm("x", **kwargs)
    assert api.counts["generation"] == 0


def test_search_converts_sources_and_excludes_urls(api):
    rows = [
        {"url": "https://excluded.test", "content": "excluded"},
        {"url": "https://empty.test", "title": "no text"},
        {"url": "https://source.test", "title": "Primary", "content": "Source excerpt."},
    ]
    retriever = OpenCodeRetriever(api, k=1, provider="exa")
    with patch("subprocess.run", return_value=response({"providerID": "exa", "results": rows})) as run:
        found = retriever(["query"], exclude_urls=["https://excluded.test"])
    assert len(found) == 1
    assert found[0]["snippets"] == ["Source excerpt."]
    assert found[0]["title"] == "Primary"
    assert retriever.receipts[0]["retrieved_at"]
    assert json.loads(run.call_args.args[0][-1]) == {"query": "query", "providerID": "exa"}


@pytest.mark.parametrize("data", [{"results": []}, {"results": [{}]}, {"results": [12]}, {"results": "wrong"}])
def test_search_failures_cannot_be_silently_swallowed_by_upstream(api, data):
    with patch("subprocess.run", return_value=response(data)):
        with pytest.raises(OpenCodeError):
            OpenCodeRetriever(api)("query")
    with pytest.raises(OpenCodeError):
        api.check()


def test_upstream_citation_cleanup_cannot_mutate_search_receipts(api):
    from knowledge_storm.interface import Retriever

    retriever = OpenCodeRetriever(api, k=1)
    data = {"providerID": "fixture", "results": [{"url": "https://source.test", "content": "Original [1] source."}]}
    with patch("subprocess.run", return_value=response(data)):
        information = Retriever(retriever).retrieve("query")
    assert information[0].snippets == ["Original  source."]
    assert retriever.receipts[0]["snippets"] == ["Original [1] source."]
    information[0].meta["query"] = "consumer edit"
    assert retriever.receipts[0]["meta"]["query"] == "query"


def test_attempt_is_persisted_before_external_dispatch(tmp_path):
    journal = tmp_path / "api-calls.json"
    api = OpenCodeAPI(executable="/usr/bin/true", journal_path=journal)

    def dispatch(*args, **kwargs):
        events = json.loads(journal.read_text())
        assert len(events) == 1
        assert events[0]["kind"] == "generation"
        assert events[0]["status"] == "started"
        return response({"text": "answer"})

    with patch("subprocess.run", side_effect=dispatch):
        assert api.generate("prompt", {}, role="qa") == "answer"
    assert json.loads(journal.read_text())[0]["status"] == "completed"


def test_failed_attempt_survives_without_cli_finalization(tmp_path):
    journal = tmp_path / "api-calls.json"
    api = OpenCodeAPI(executable="/usr/bin/true", journal_path=journal)
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("fixture", 1)):
        with pytest.raises(OpenCodeError):
            api.generate("prompt", {}, role="qa")
    assert json.loads(journal.read_text())[0]["status"] == "failed"
