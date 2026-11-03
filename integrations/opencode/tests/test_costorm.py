import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import dspy
import numpy as np
import pytest
from knowledge_storm.collaborative_storm.engine import CoStormRunner

from costorm_runner import FailFastLoggingWrapper, InjectedCoStormRunner, LM_ROLES, LocalEncoder, build_runner
from opencode_backend import OpenCodeAPI, OpenCodeError, OpenCodeLM
from run_costorm import FixtureRetriever, cited_report, parse_args, save_state


@pytest.fixture(autouse=True)
def forbid_litellm_calls():
    with patch("litellm.completion", side_effect=AssertionError("LiteLLM completion forbidden")), patch(
        "litellm.embedding", side_effect=AssertionError("LiteLLM embedding forbidden")
    ):
        yield


@pytest.fixture
def api():
    return OpenCodeAPI(executable="/usr/bin/true")


def test_real_dspy_prediction_uses_opencode_lm(api):
    lm = OpenCodeLM(api, model="openai/test", role="qa", research_brief="Use independent fidelity measurements.")
    with patch.object(api, "generate", return_value="42") as call:
        with dspy.settings.context(lm=lm):
            answer = dspy.Predict("question -> answer")(question="What is six times seven?")
    assert answer.answer == "42"
    assert "What is six times seven?" in call.call_args.args[0]
    assert "Use independent fidelity measurements." in call.call_args.args[0]


def test_all_six_roles_use_api_and_same_local_encoder(api):
    encoder = LocalEncoder(smoke=True)
    with patch("knowledge_storm.collaborative_storm.engine.Encoder", side_effect=AssertionError("remote encoder forbidden")):
        runner = build_runner(api, model="openai/test", variant="low", topic="Fixture", retriever=FixtureRetriever(), encoder=encoder, research_brief="Project-specific fidelity requirements.")
    assert isinstance(runner, CoStormRunner)
    assert set(runner.lm_config.__dict__) == set(LM_ROLES)
    for role in LM_ROLES:
        lm = getattr(runner.lm_config, role)
        assert isinstance(lm, OpenCodeLM)
        assert lm.api is api
        assert lm.role == role
        assert lm.research_brief == "Project-specific fidelity requirements."
    assert runner.runner_argument.topic == "Fixture"
    assert runner.encoder is runner.knowledge_base.encoder is runner.discourse_manager.encoder is encoder
    assert runner.discourse_manager.moderator.encoder is encoder


@pytest.mark.parametrize("method", ["warm_start", "step", "generate_report", "to_dict"])
def test_orchestration_is_upstream_not_an_imitation(method):
    assert getattr(InjectedCoStormRunner, method) is getattr(CoStormRunner, method)


def assigned_attributes(method):
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    return {
        node.attr for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        and node.value.id == "self" and isinstance(node.ctx, ast.Store)
    }


def test_constructor_seam_tracks_pinned_upstream_state():
    assert assigned_attributes(InjectedCoStormRunner.__init__) == assigned_attributes(CoStormRunner.__init__)


def test_upstream_resume_cannot_reenable_remote_defaults():
    with pytest.raises(NotImplementedError, match="default OpenAI"):
        InjectedCoStormRunner.from_dict({})


def test_checkpoints_use_the_logger_nonresetting_contract(api, tmp_path):
    runner = build_runner(api, model="openai/test", variant="low", topic="Fixture", retriever=FixtureRetriever(), encoder=LocalEncoder(smoke=True))
    with runner.logging_wrapper.log_pipeline_stage("test"):
        pass
    save_state(tmp_path, runner)
    save_state(tmp_path, runner)
    assert (tmp_path / "state.json").is_file()
    assert "test" in __import__("json").loads((tmp_path / "log.json").read_text())
    assert "test" in runner.logging_wrapper.logging_dict


def test_local_encoder_shapes_order_duplicates():
    encoder = LocalEncoder(smoke=True)
    texts = ["branch fruit", "camera depth", "branch fruit"]
    batch = encoder.encode(texts)
    assert batch.shape == (3, 384)
    np.testing.assert_array_equal(batch[0], batch[2])
    np.testing.assert_array_equal(batch[0], encoder.encode(texts[0]))
    assert encoder.encode([]).shape == (0, 384)


def test_semantic_encoder_is_cpu_and_normalized():
    model = SimpleNamespace(
        get_embedding_dimension=lambda: 2,
        encode=lambda texts, **kwargs: np.asarray([[1.0, 0.0] for _ in texts]),
    )
    with patch("sentence_transformers.SentenceTransformer", return_value=model) as constructor:
        encoder = LocalEncoder("local/model")
        assert encoder.encode("x").shape == (2,)
    constructor.assert_called_once_with("local/model", device="cpu")


def test_stage_exception_is_not_swallowed():
    config = SimpleNamespace(collect_and_reset_lm_usage=lambda: {}, collect_and_reset_lm_history=lambda: [])
    logger = FailFastLoggingWrapper(config)
    with pytest.raises(RuntimeError, match="broken"):
        with logger.log_pipeline_stage("stage"):
            raise RuntimeError("broken")
    assert not logger.pipeline_stage_active
    assert "stage" in logger.dump_logging_and_reset(False)


def test_citations_resolve_to_actual_retrieved_urls():
    source = SimpleNamespace(title="Primary", url="https://source.test")
    runner = SimpleNamespace(knowledge_base=SimpleNamespace(info_uuid_to_info_dict={1: source}))
    report = cited_report(runner, "# Topic\nFact.[1]", smoke=False)
    assert "https://source.test" in report
    assert "not a verified scientific result" in report
    assert "INTEGRATION SMOKE TEST" in cited_report(runner, "Fact.[1]", smoke=True)
    for bad in ["", "No citations.", "Unknown.[2]", "Bad.[1][-1]"]:
        with pytest.raises(OpenCodeError):
            cited_report(runner, bad, smoke=False)


@pytest.mark.parametrize("flag", ["--turns", "--experts", "--expert-turns", "--max-calls", "--max-searches"])
def test_cli_rejects_nonpositive_limits(flag):
    with pytest.raises(SystemExit):
        parse_args(["--model", "fixture/model", flag, "0"])
