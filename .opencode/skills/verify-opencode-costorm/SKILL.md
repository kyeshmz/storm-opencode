---
name: verify-opencode-costorm
description: Verify this fork's OpenCode Co-STORM CLI, local upstream-source binding, bounded recovery, source receipts and offline archive publication before changing or releasing it.
---

# Verify OpenCode Co-STORM

Run from this fork's repository root. Use [the feature map](features/README.md). Do not read credentials, change account selection, make model/search calls, or launch research merely to run the offline checks. Preserve upstream source and licence unless an explicit task changes them.

## Launch

Use the existing Python 3.11 integration environment. Dependency setup, when authorized, is:

```bash
uv sync --project integrations/opencode --frozen
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --project integrations/opencode --frozen --offline python integrations/opencode/run_costorm.py --help
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --project integrations/opencode --frozen --offline python integrations/opencode/run_batch.py --help
python3 integrations/opencode/publish_research.py --help
```

Help must exit zero without research, account access or a server. The subproject must use the fork's local `knowledge_storm` source rather than a remote installed copy. Do not install a new runtime or modify the root package to fix unrelated setup.

## Doctor

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --project integrations/opencode --frozen --offline python -m pytest -c integrations/opencode/pyproject.toml integrations/opencode/tests -q
```

Require all adapter/publication tests to pass, including local-source provenance. This is offline software proof, not provider access or research quality. When authorized to inspect a shared server, `opencode api get /api/info` is read-only. Use the documented executable override if the CLI is not on `PATH`. Do not infer active subscription billing from the existence of OAuth accounts.

## Drive

Reuse the existing pytest/CLI harness. For authorized live proof, run a new fixture directory with `run_costorm.py --smoke --model` set to an explicitly chosen connected model, one expert and two additional turns. Fixture sources and lexical embeddings are invented software-test inputs, never research evidence. A successful fixture must have a completed manifest, cited report and OpenCode LM history. No live calls are part of the default proof.

For real research, supply the intended topic/brief and explicit model. Inspect source receipts and completed report bytes. Completion cannot establish primary-source validity, rights, calibrated simulation or downstream transfer. Only publish completed artifacts after source-run verification.

## Evidence

Keep command output, exit statuses and artifact-check JSON in ignored `outputs/` or `.audit/`. Raw runtime state/logs stay local. Check a published snapshot with `publish_research.py --check SNAPSHOT`; relative paths are fork-root relative, so use an absolute archive path outside this checkout. The checker must not import or edit that archive. Test a fresh exported checkout to ensure offline proof does not depend on private runtime files or the original machine. The environment variable in the offline commands uses LiteLLM's bundled cost map rather than fetching updates during import.

## Cleanup

Help and offline tests create no service. Owned foreground fixtures exit themselves. Do not kill by process name. Verify the recorded PID/command before stopping an owned controller; its process-group cleanup must cover descendants after worker exit. Never delete shared OpenCode state, credentials, user research or unrelated directories. Keep verification evidence after temporary fixture cleanup.

## Helpers

Use the flat CLI modules and `integrations/opencode/tests/`. No competing engine or test framework is installed. The integration's local environment and generated run/publication directories are ignored. Audit the full public diff for local paths, account labels, private reports, logs, tokens, model weights and caches before pushing.
