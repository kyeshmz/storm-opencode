# Archive portability and public release

## Sub-features

- Verify completed source runs before publishing a new immutable subset.
- Preserve missing stages, frozen inputs and failed-run metadata.
- Check current and supported legacy archives without original runtime checkpoints.
- Exclude local paths, account details, research outputs, credentials and caches from the public diff.

## How to get to it (user POV)

Run `python3 integrations/opencode/publish_research.py --help`. Use `--check` on an explicitly selected existing snapshot for a read-only check, including a snapshot outside this repository. Publication needs a new output path and never overwrites an archive.

## Driving it with pytest and the CLI

Run the full integration tests. Require corruption, semantic inconsistency, unexpected file, unsafe-input, traversal, symlink, nesting, duplicate-completion and overwrite cases to fail. Verify current and supported legacy schema checks in an isolated temporary checkout with no local run folders. Inspect staged paths and scan for secrets or private transcripts before push. Confirm upstream licence/citations are retained and the engine is not silently imported from another checkout.

## Gotchas

Hash-protected bytes are not signed provenance or claim verification. Do not publish private research merely because the publisher can archive it. Explicit read-only archive selection is not permission to traverse beyond that archive's root. Public release does not authorize model, search, asset or training costs.
