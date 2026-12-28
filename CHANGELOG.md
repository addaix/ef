# Changelog

All notable changes to this project are documented in this file.

The format is inspired by [Keep a Changelog](https://keepachangelog.com/);
each section corresponds to a git version tag (which is also the release
published to PyPI). Entries are commit subjects and PR titles, verbatim.

## [Unreleased]

The ids of indexed segments change. An index built by an earlier version still opens and
answers; `diagnose` reports its sources as misconfigured, and `materialize`, `refresh` or
`rebuild` brings it up to date, once.

- An index keeps every segment of every source: a text that two sources share, or that one source repeats, no longer overwrites the other copy, and deleting one source leaves the text of the other. The `id` of a search result is now made from the source and the segment; `parent_id` follows. An id chosen by a custom segmenter is in `metadata["segment_id"]`, unless the segment has that key already
- `register_config` with a name already in use forgets the former config, as documented, and `materialize` deletes its documents when it has written the new ones
- `materialize` and `ingest` add and rewrite, and copies that used to overwrite each other now stay: after renaming a source or editing one, `refresh` removes what is gone
- An index that a full `refresh`, a `rebuild` or a replaced config leaves empty takes vectors of another width
- A source of which only some documents were written, or are left, is reported by `diagnose` as stale, and `refresh` completes it. Each document now records the number of segments of its source; for an index written by 0.1.32 or earlier nothing changes until it is written again
- When the store fails while a collection is created again for another width, the next call of the manager creates it, empty, where `materialize`, `refresh` and `rebuild` failed until now on some stores: a `search` before `materialize` then finds nothing
- With `auto_refresh`, a source that is added or edited while the index holds only documents of a config that was replaced waits for `materialize` of the whole corpus; the documents of an edited source no longer leave the index before that. A deletion is applied at once, as before

The rest of this section came with 0.1.31.

Indexes built by an earlier version are computed again once, for configs that use
overlapping chunks (the default), a wrapped segmenter, a token counter
without a `tokenizer` name, a `FunctionSegmenter` with non-default settings or over a
callable without a name, a `NormalizingEmbedder` or a `MultiEmbedder`: `diagnose` reports
them as misconfigured, and `refresh` or `rebuild` brings them up to date. Call one of
these on a persistent index: `materialize` alone adds the new segments beside the old ones. An
object that such a callable holds, other than a container or a dataclass, is known by its
`repr`; when that has a memory address, by its attributes if it is callable, else by its type.

- The identity of a segmenter made by `with_overlap`, `hierarchical` or `materialise`, and of a normalizing or routing embedder, includes its settings and what it wraps; a token counter given without a `tokenizer` name counts too. A lambda, a closure or a bound method is still known by its name only
- The overlap between two chunks is never larger than `chunk_overlap`; it is empty when the last piece alone is larger, and shorter when the next piece would make the chunk larger than `chunk_size`
- Collections are named with letters, digits and underscores (`ef_default`); a collection stored under the former name (`ef:default`) is still found and used
- `RetryingEmbedder` retries a 429 or 5xx answer of the Cohere, Voyage and Gemini adapters, and a failed connection
- `materialize` embeds the segments of several sources in one call, up to 1024 segments or 100,000 characters

## [0.1.33] - 2026-12-28

- An index written in part is reported and completed; a lost collection is created again ([#61](https://github.com/addaix/ef/pull/61))

## [0.1.32] - 2026-12-26

- An index keeps every segment of every source; a replaced config is forgotten ([#59](https://github.com/addaix/ef/pull/59))

## [0.1.31] - 2026-12-23

- Identities follow every setting; overlap stays within bounds; many short sources cost one embedder call ([#58](https://github.com/addaix/ef/pull/58))

## [0.1.20] - 2026-06-16

- Use get_embedding_dimension (drop sentence-transformers FutureWarning) ([#33](https://github.com/thorwhalen/ef/pull/33))

## [0.1.19] - 2026-06-11

### Added

- feat(evaluation): publish RETRIEVAL_METRICS as the public metric registry ([#32](https://github.com/thorwhalen/ef/pull/32))

## [0.1.18] - 2026-05-27

- ci: refresh stub for new permissions block
- ci: refresh stub for new permissions block
- ci: switch to wads reusable workflow stub

## [0.1.17] - 2026-05-22

- BYOK: thread a per-call embedder_api_key into create_corpus ([#31](https://github.com/thorwhalen/ef/pull/31))

## [0.1.16] - 2026-05-21

- EfService: add per-instance default_embedder hook ([#29](https://github.com/thorwhalen/ef/pull/29))

## [0.1.15] - 2026-05-21

- Adapt to vd 0.2.0: drop the dummy-embedder workaround ([#27](https://github.com/thorwhalen/ef/pull/27))

## [0.1.14] - 2026-05-21

- Phase 2b: explore() orchestrator + EfService.explore_corpus ([#26](https://github.com/thorwhalen/ef/pull/26))

## [0.1.13] - 2026-05-21

- Phase 2a: ef/service.py — EfService stateless-bridge facade ([#24](https://github.com/thorwhalen/ef/pull/24))

## [0.1.12] - 2026-05-21

- Add Cohere / Voyage / Gemini embedder adapters ([#21](https://github.com/thorwhalen/ef/pull/21))

## [0.1.11] - 2026-05-20

- ef Phase 8: demote the visualization pipeline to layer L5 "explore" ([#19](https://github.com/thorwhalen/ef/pull/19))

## [0.1.10] - 2026-05-20

- ef Phase 7: RAG-plug-in retrieve() + evaluation hookpoints ([#17](https://github.com/thorwhalen/ef/pull/17))

## [0.1.9] - 2026-05-20

- ef Phase 6: refresh (explicit + auto) + the four staleness diagnostics ([#15](https://github.com/thorwhalen/ef/pull/15))

## [0.1.8] - 2026-05-20

- Add HashingEmbedder — the dependency-free default embedder ([#13](https://github.com/thorwhalen/ef/pull/13))
- Phase 5: "ready search" + one-shot ingest + the config layer ([#11](https://github.com/thorwhalen/ef/pull/11))

## [0.1.7] - 2026-05-20

- ef Phase 4: the ArtifactGraph core — a content-addressed producer graph ([#9](https://github.com/thorwhalen/ef/pull/9))

## [0.1.6] - 2026-05-20

- Phase 3: the Corpus abstraction + ChangeDetecting wrapper ([#7](https://github.com/thorwhalen/ef/pull/7))

## [0.1.5] - 2026-05-20

- ef Phase 2: the Segmenter facade — data model, protocol, default splitter ([#5](https://github.com/thorwhalen/ef/pull/5))

## [0.1.4] - 2026-05-20

- ef Phase 1: the Embedder facade — protocol, wrappers, adapters ([#3](https://github.com/thorwhalen/ef/pull/3))

## [0.1.3] - 2026-05-20

- Add design notes, use-case catalogue, and ef-architecture dev skill ([#1](https://github.com/thorwhalen/ef/pull/1))

## [0.1.2] - 2026-05-19

- Migrate to wads uv-based CI
- Add initial Jupyter notebook with imports for tonal and i2.castgraph
- improvements
- Refactor code examples in documentation to suppress output; update import paths for clusterers; enhance CI workflow with Python 3.10 and 3.12 support; add .gitignore for build artifacts; create initial Jupyter notebook demo; establish pytest configuration for testing.
- license
- 0.1.1:
- Initial commit
