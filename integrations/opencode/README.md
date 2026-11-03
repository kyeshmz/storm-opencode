# Co-STORM through OpenCode

This adapter runs Stanford's actual Co-STORM orchestration with text generation
and web search routed through an existing authenticated OpenCode server. It does
not replace Co-STORM with research subagents or use `opencode run`.

The fork starts from [stanford-oval/storm](https://github.com/stanford-oval/storm)
at `fb951af7744dab086e34962e9bc6fe878e145f83`. The local `knowledge-storm==1.1.1`
source in this checkout is the dependency, not a separate Git or PyPI copy.
Stanford's attribution and the [MIT license](../../LICENSE) apply.

## Setup and tests

Use Python 3.11, [uv](https://docs.astral.sh/uv/), and an OpenCode CLI/server that
supports `opencode api`, `POST /api/experimental/generate/text`, and
`POST /api/websearch`. Authenticate and configure providers in OpenCode, not in
this adapter. No provider credentials belong in this directory.

From the fork root:

```sh
cd integrations/opencode
uv sync --frozen --python 3.11
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --frozen --offline pytest -q
```

The standalone environment pins DSPy 2.4.9, CPU-only torch 2.10.0, and the remaining
dependencies in `uv.lock`. Tests use fixtures or mocks. They do not make model or
search requests and do not establish scientific validity.

## Run your own topic

Write a short topic title and a separate research brief. The brief is persistent
context for every LM role, not a replacement for each DSPy task's output format.
Neutral starter files are in `topics/research-topic.txt` and
`topics/research-brief.md`. Both can be overridden:

```sh
uv run --frozen python run_costorm.py \
  --model PROVIDER_ID/MODEL_ID \
  --topic-file topics/research-topic.txt \
  --brief-file topics/research-brief.md
```

Replace the model placeholder with a provider/model available on your OpenCode
connection. There is no default model or forced variant. Pass `--variant NAME`
only if that model supports it. `--opencode PATH` selects a CLI executable and
`--server URL` forwards an existing server connection to the CLI.

Runs create new directories under `../../outputs/costorm-runs/<UTC timestamp>`.
`--output-dir` can choose another new repository-local directory. Existing
directories are never overwritten. Live outputs and environments are ignored by
Git. Do not commit raw runs, prompts, receipts, briefs, or account information.

## Architecture and limits

- `costorm_runner.py` injects six OpenCode-backed LM roles, retrieval, and a local
  encoder. Question answering, discourse management, utterance polishing,
  warm-start outlines, question asking, and knowledge-base operations use the
  same selected model. Warm start, turns, mind-map insertion, and report generation
  remain inherited from the pinned upstream implementation.
- `opencode_backend.py` uses the CLI's authenticated stateless HTTP transport.
  Calls are serialized. A durable journal records attempts before dispatch.
  A failure is sticky, with no automatic transport retry. Resume paths that would
  recreate upstream OpenAI defaults are disabled.
- Semantic embeddings use `sentence-transformers/all-MiniLM-L6-v2` locally on CPU.
  First use may download model weights. `--encoder-model` can select a local model
  path. Embeddings do not use a remote embedding API. Web search uses OpenCode's
  configured search provider or an explicit `--search-provider`.
- Generation and search may have separate provider billing. Client caps count
  attempts, including DSPy field-completion retries, not provider-internal
  retries. The text endpoint does not report measured token usage or cost.
  Sampling kwargs such as temperature and max tokens are not forwarded.
- Defaults cap a single run at 100 generation attempts and 30 search attempts.
  `--max-calls`, `--max-searches`, and `--timeout` set explicit limits. The CLI
  request body is capped at 120 KB. Incomplete expert workers, empty search
  results, failed calls, and unresolved report citations fail the run.
- Partial checkpoints and terminal status remain after failure. A completed
  execution is still an unreviewed draft. Search excerpts and resolvable citations
  are not independent claim verification.

`--smoke` still uses real, billable OpenCode generation. It substitutes invented
`.invalid` sources and lexical embeddings, not real research. Its report is
conspicuously marked as a fixture. Use `pytest` for offline checks.

## Optional citrus batches

`trees` and `quality` are public examples, not assumptions about custom topics.
Each example has an overview, six focused titles, and its own brief. Select one
explicitly:

```sh
uv run --frozen python run_batch.py --study trees --model PROVIDER_ID/MODEL_ID
uv run --frozen python run_batch.py --study quality --model PROVIDER_ID/MODEL_ID
```

The batch controller freezes inputs, runs one child process group at a time,
checks runtime hashes, and stops on the first failure. The chain is bounded by
820 generation attempts, 270 search attempts, a default two-hour deadline, and
30 minutes per pass. It terminates owned process groups before reconciling usage.

An explicit `--continue-batch REPOSITORY_LOCAL_PATH --model PROVIDER_ID/MODEL_ID`
starts a new directory for a stopped batch. It preserves completed passes,
original inputs, cumulative API expenditure, and the absolute deadline. Unknown
expenditure prohibits continuation. `--extend-deadline-seconds N` explicitly
extends time, never API budgets. Nothing retries or restarts automatically.

## Offline artifact checks and publication

```sh
uv run --frozen python verify_run.py ../../outputs/costorm-runs/RUN
uv run --frozen python publish_research.py \
  --output-dir outputs/research-snapshots/NEW_SNAPSHOT
uv run --frozen python publish_research.py \
  --check outputs/research-snapshots/NEW_SNAPSHOT
```

Publisher paths are relative to the fork root, regardless of the current working
directory. The default `--runs-dir` is `outputs/costorm-runs`. Publication supports
the two example inventories. Inspect inputs and receipts for sensitive material
before choosing to publish them. The allowlist retains reports, source receipts,
briefs, frozen example inputs, API event metadata, and observed batch histories.
It excludes checkpoints, prompt logs, console logs, caches, and unrelated files.
Publication verifies the original artifact contract before copying reports and
creates an immutable new snapshot with file hashes and explicit review caveats.

`--check` accepts an explicit absolute archive path outside this checkout. It
reads only that artifact, does not reopen live run paths recorded as provenance,
and makes no requests. Current and legacy snapshot/batch schemas can be checked.
File-map, citation, brief-hash, API-accounting, traversal, and symlink checks remain
mandatory. Neither command grants scientific approval or rights clearance.
