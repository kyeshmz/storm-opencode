"""Keep upstream Co-STORM orchestration; inject its LM/retrieval/encoder dependencies."""

from contextlib import contextmanager
import time

import numpy as np
from knowledge_storm.collaborative_storm.engine import (
    CoStormRunner,
    CollaborativeStormLMConfigs,
    DiscourseManager,
    RunnerArgument,
)
from knowledge_storm.dataclass import KnowledgeBase
from knowledge_storm.logging_wrapper import LoggingWrapper

from opencode_backend import OpenCodeLM


LM_ROLES = (
    "question_answering_lm",
    "discourse_manage_lm",
    "utterance_polishing_lm",
    "warmstart_outline_gen_lm",
    "question_asking_lm",
    "knowledge_base_lm",
)


class LocalEncoder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", *, smoke=False):
        self.smoke = smoke
        if smoke:
            from sklearn.feature_extraction.text import HashingVectorizer

            self.model = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2")
            self.name = "hashing-384-INTEGRATION-FIXTURE-ONLY"
            self.dimension = 384
        else:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name, device="cpu")
            self.name = model_name
            self.dimension = self.model.get_embedding_dimension()

    def encode(self, texts, max_workers=5):
        single = isinstance(texts, str)
        values = [texts] if single else list(texts)
        if not values:
            return np.empty((0, self.dimension), dtype=np.float32)
        if self.smoke:
            vectors = self.model.transform(values).toarray().astype(np.float32)
        else:
            vectors = self.model.encode(values, normalize_embeddings=True, show_progress_bar=False)
        return vectors[0] if single else vectors

    def get_total_token_usage(self, reset=False):
        return 0  # Local computation, no embedding API requests.


class FailFastLoggingWrapper(LoggingWrapper):
    """Upstream suppresses stage exceptions; a failed run must not look completed."""

    @contextmanager
    def log_pipeline_stage(self, pipeline_stage):
        if self.pipeline_stage_active:
            raise RuntimeError("Overlapping Co-STORM pipeline stages")
        started = time.monotonic()
        self._pipeline_stage_start(pipeline_stage)
        try:
            yield
        finally:
            self.logging_dict[pipeline_stage]["total_wall_time"] = time.monotonic() - started
            self._pipeline_stage_end()
            self.event_stack.clear()


class InjectedCoStormRunner(CoStormRunner):
    """The pinned upstream constructor hardcodes Encoder(). Only replace that seam.

    warm_start, step, generate_report, mind-map insertion, agents and turn policy
    are inherited unchanged. No global monkeypatch or replacement algorithm.
    """

    def __init__(self, *, lm_config, runner_argument, logging_wrapper, rm, encoder):
        self.runner_argument = runner_argument
        self.lm_config = lm_config
        self.logging_wrapper = logging_wrapper
        self.callback_handler = None
        self.rm = rm
        self.encoder = encoder
        self.conversation_history = []
        self.warmstart_conv_archive = []
        self.knowledge_base = KnowledgeBase(
            topic=runner_argument.topic,
            knowledge_base_lm=lm_config.knowledge_base_lm,
            node_expansion_trigger_count=runner_argument.node_expansion_trigger_count,
            encoder=encoder,
        )
        self.discourse_manager = DiscourseManager(
            lm_config=lm_config,
            runner_argument=runner_argument,
            logging_wrapper=logging_wrapper,
            rm=rm,
            encoder=encoder,
            callback_handler=None,
        )

    @classmethod
    def from_dict(cls, *args, **kwargs):
        raise NotImplementedError(
            "Upstream resume recreates default OpenAI clients. Start a new adapter run instead."
        )


def build_runner(api, *, model, variant, topic, retriever, encoder, experts=3, turns_per_expert=1, research_brief=""):
    config = CollaborativeStormLMConfigs()
    for role in LM_ROLES:
        getattr(config, f"set_{role}")(OpenCodeLM(
            api, model=model, variant=variant, role=role, research_brief=research_brief
        ))
    args = RunnerArgument(
        topic=topic,
        retrieve_top_k=3,
        max_search_queries=1,
        max_search_queries_per_turn=1,
        warmstart_max_num_experts=experts,
        warmstart_max_turn_per_experts=turns_per_expert,
        warmstart_max_thread=1,
        max_thread_num=1,
        max_search_thread=1,
        max_num_round_table_experts=2,
    )
    return InjectedCoStormRunner(
        lm_config=config,
        runner_argument=args,
        logging_wrapper=FailFastLoggingWrapper(config),
        rm=retriever,
        encoder=encoder,
    )
