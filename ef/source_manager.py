"""The search facade — one-shot :func:`ingest`, :class:`SearchableCorpus`, :class:`SourceManager`.

This is where ``ef``'s layers come together. Phases 1–4 built the parts — a
:class:`~ef.corpus.Corpus`, a :class:`~ef.segmenters.Segmenter`, an
:class:`~ef.embedders.Embedder`, the content-addressed
:class:`~ef.artifact_graph.ArtifactGraph` — and this module wires
**corpus → segment → embed → vd** into a usable search facade with the
progressive disclosure ``ef`` promises:

- **The light path** — :func:`ingest` — one line. A list of strings (or any
  corpus) in, a :class:`SearchableCorpus` out, ``search(query)`` ready.
- **The heavy path** — :class:`SourceManager` — the same machinery with the
  components named explicitly and **multiple configs** (a config is one
  segmenter+embedder pipeline). Two configs that share a step share that step's
  artifacts in the :class:`~ef.artifact_graph.ArtifactGraph` for free — config
  branching costs only the divergent cone.
- **Keeping it fresh** — :meth:`SourceManager.diagnose` reports how far the
  index has drifted from the corpus (the four staleness conditions);
  :meth:`SourceManager.refresh` re-syncs it. Pass ``auto_refresh=True`` to keep
  the index live as the corpus is edited. See :mod:`ef.diagnostics` and
  :mod:`ef.refresh`.

How the wiring works (one source, one config):

1. the source is a graph **leaf**, keyed by :func:`~ef.corpus.content_hash`;
2. a ``segment`` :class:`~ef.artifact_graph.ProducerSpec` over that leaf →
   a ``list`` of :class:`~ef.segments.Segment`\\ s;
3. an ``embed`` :class:`~ef.artifact_graph.ProducerSpec` over the segment
   artifact → an ``(n, dim)`` array;
4. each ``(segment, vector)`` pair is written into a ``vd`` collection as a
   :class:`vd.Document`, with ``source_id`` / ``source_hash`` / ``config_hash``
   recorded in its metadata.

``ef`` owns the embedding: it always supplies vectors to ``vd`` (the index is
``vd``'s job, the vectors are ``ef``'s — design notes §7), and at query time it
embeds the query with ``input_type="query"`` and hands ``vd`` the vector.

Example — the light path, end to end, offline:

>>> import numpy as np
>>> from ef import ingest, as_embedder
>>> toy = as_embedder(
...     lambda texts: np.array(
...         [[t.count('a'), t.count('e'), t.count('o')] for t in texts], dtype=float
...     ),
...     model_id='toy-vowels@3',
... )
>>> idx = ingest(['apple orchard', 'ocean breeze', 'green meadow'], embedder=toy)
>>> hits = idx.search('ocean breeze', limit=2)
>>> hits[0].segment['text']
'ocean breeze'
>>> round(hits[0].score, 6)
1.0
>>> hits[0].source_id is not None
True

And the true light path — no ``embedder`` at all, nothing to install beyond
``ef`` itself (the default is the dependency-free
:class:`~ef.embedders.HashingEmbedder`):

>>> idx = ingest(['apple orchard', 'ocean breeze', 'green meadow'])
>>> idx.search('ocean breeze', limit=1)[0].segment['text']
'ocean breeze'
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ef.artifact_graph import ArtifactGraph, ArtifactId, producer_spec
from ef.config import ConfigId, PipelineSpec, config_id
from ef.corpus import (
    ChangeDetectingCorpus,
    ChangeEvent,
    CorpusDiff,
    as_corpus,
    content_hash,
)
from ef.diagnostics import (
    SEGMENT_COUNT_KEY,
    SEGMENT_ID_KEY,
    StalenessReport,
    diagnose,
    indexed_state,
)
from ef.embedder_adapters import as_embedder
from ef.embedders import Embedder, EmbedderError
from ef.hashing import canonical_json, sha256_hex
from ef.ops import embed_step, segment_step
from ef.refresh import (
    RefreshMode,
    RefreshReport,
    delete_source_documents,
    plan_refresh,
    prune_dead_leaves,
    refresh_on_change,
)
from ef.segmenter_adapters import as_segmenter
from ef.segments import Segment, make_segment, segment_id

__all__ = [
    "DEFAULT_EMBEDDER",
    "SearchHit",
    "SearchableCorpus",
    "SourceManager",
    "hits_to_segments",
    "ingest",
]


#: The model name :func:`ingest` / :class:`SourceManager` resolve an absent
#: ``embedder`` to — :class:`~ef.embedders.HashingEmbedder`, the dependency-free
#: default (numpy only, no extra to install). It is a lexical embedder; pass an
#: explicit ``embedder`` (``"st:..."``, ``"openai:..."``, …) for neural
#: semantic quality.
DEFAULT_EMBEDDER = "hashing"

#: Segments that :meth:`SourceManager.materialize` collects, from as many sources as
#: it takes, before it embeds them in one call and writes them.
EMBED_BATCH_SEGMENTS = 1024

#: The same limit in characters. Hosted embedders cap the tokens of one request (120,000
#: for some models, 300,000 for others); a character is seldom more than one token.
EMBED_BATCH_CHARS = 100_000

#: Longest part of a config name kept in its collection name (Pinecone, the
#: strictest backend, allows 45 characters and counts each ``_`` twice).
_MAX_STEM_LENGTH = 20

#: Metadata keys ``ef`` reserves on every ``vd`` document it writes. Provenance
#: (``source_id`` / ``source_hash`` / ``config_hash`` — the latter two are
#: Phase-6 staleness-filter keys) and the promoted :class:`~ef.segments.Segment`
#: fields that ``vd``'s flat document model cannot hold top-level. A segment's
#: own ``metadata`` must not use these keys — they would not round-trip.
_RESERVED_METADATA_KEYS = (
    "source_id",
    "source_hash",
    "config_hash",
    SEGMENT_ID_KEY,
    SEGMENT_COUNT_KEY,
)
_PROMOTED_SEGMENT_FIELDS = ("parent_id", "index", "start", "end", "tokens")


# ---------------------------------------------------------------------------
# The search result
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One ranked search result — a :class:`~ef.segments.Segment` and its score.

    :meth:`SearchableCorpus.search` / :meth:`SourceManager.search` return a
    ranked ``list`` of these. Keeping :class:`~ef.segments.Segment` (the
    interchange ``TypedDict``) pure of a result-only ``score`` key, a
    :class:`SearchHit` *wraps* it alongside the similarity ``score`` and the
    ``source_id`` of the document the segment was cut from.

    Attributes:
        segment: the matched segment — the canonical :class:`~ef.segments.Segment`.
        score: the similarity score from the vector store (higher = closer).
        source_id: the corpus key of the source document, if recorded.

    >>> hit = SearchHit(segment={'text': 'hi', 'id': 'x'}, score=0.9, source_id='doc-1')
    >>> hit.segment['text'], hit.score, hit.source_id
    ('hi', 0.9, 'doc-1')
    """

    segment: Segment
    score: float
    source_id: str | None = None


@dataclass(frozen=True, slots=True)
class _SegmentedSource:
    """A source on its way into an index: its segments, and its vectors if cached."""

    source_id: str
    leaf: str
    artifact: ArtifactId  # of the vectors
    segments: list[Segment]
    vectors: Any


def hits_to_segments(hits: Iterable[SearchHit]) -> list[Segment]:
    """Project :class:`SearchHit`\\ s to plain :class:`~ef.segments.Segment`\\ s.

    The shape :meth:`SearchableCorpus.retrieve` / :meth:`SourceManager.retrieve`
    hand to an external RAG/agent framework — the RAG-plug-in surface (design
    notes §F5). A :class:`SearchHit` carries an ``ef``-specific ``score`` and
    ``source_id``; a :class:`~ef.segments.Segment` is a plain ``TypedDict`` an
    external framework already understands (and trivially adapts to a LangChain
    ``Document`` / LlamaIndex ``TextNode`` / a Ragas ``retrieved_contexts``
    ``list[str]`` via ``[s["text"] for s in segments]``).

    The similarity ``score`` is dropped — :class:`~ef.segments.Segment` is the
    interchange type and stays pure of a result-only key (call :meth:`search`
    when the score matters). Provenance is *not* lost: each hit's ``source_id``
    is folded into the segment's ``metadata`` under the conventional ``"source"``
    key (one of :data:`~ef.segments.PROMOTED_METADATA_KEYS`), so a plain segment
    still records which source document it was retrieved from. A segment that
    already carries ``metadata["source"]`` keeps its own value.

    >>> hit = SearchHit(segment={'text': 'hi', 'id': 'x'}, score=0.9, source_id='doc-1')
    >>> segs = hits_to_segments([hit])
    >>> segs[0]['text'], segs[0]['metadata']['source']
    ('hi', 'doc-1')
    >>> 'score' in segs[0]                          # the score is not a Segment key
    False
    """
    segments: list[Segment] = []
    for hit in hits:
        segment: Segment = dict(hit.segment)  # type: ignore[assignment]
        if hit.source_id is not None:
            metadata = dict(segment.get("metadata") or {})
            metadata.setdefault("source", hit.source_id)
            segment["metadata"] = metadata
        segments.append(segment)
    return segments


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_floats(vector: Any) -> list[float]:
    """Coerce a vector (``ndarray`` row, list, …) into a plain ``list[float]``."""
    tolist = getattr(vector, "tolist", None)
    seq = tolist() if tolist is not None else vector
    return [float(x) for x in seq]


#: Embedder spec prefixes whose adapters accept an ``api_key`` — the hosted
#: embedding APIs. A per-call key is forwarded only for these (see
#: :func:`_coerce_embedder`); the hashing / sentence-transformers / HTTP /
#: callable factories take no ``api_key`` and would reject the kwarg.
_API_KEY_PROVIDERS = ("openai:", "cohere:", "voyage:", "gemini:")


def _coerce_embedder(embedder: Any, *, api_key: str | None = None) -> Embedder:
    """Coerce an embedder argument, defaulting ``None`` to :data:`DEFAULT_EMBEDDER`.

    When ``api_key`` is given *and* ``embedder`` is a hosted-API provider spec
    (``"openai:…"``, ``"cohere:…"``, ``"voyage:…"``, ``"gemini:…"``), the key is
    forwarded to that adapter — the per-call bring-your-own-key seam. It is
    *not* forwarded to any other embedder kind (hashing / sentence-transformers
    / HTTP / callable), whose factories take no ``api_key``.
    """
    if embedder is None:
        embedder = DEFAULT_EMBEDDER
    if (
        api_key
        and isinstance(embedder, str)
        and embedder.startswith(_API_KEY_PROVIDERS)
    ):
        return as_embedder(embedder, api_key=api_key)
    return as_embedder(embedder)


def _indexed_segments(source_id: str, segments: list[Segment]) -> list[Segment]:
    """``segments`` as an index holds them: one id per source and segment.

    A segment's own id tells its content only, so two sources with a common piece (a
    footer, a licence), or one source that repeats a piece, would share a document. The
    new id counts the repetitions, not the place, so a piece keeps it when others move.

    A ``parent_id`` that names a segment of the same source follows it to its new id
    (the first one, when the source repeats the parent). An id that the segmenter chose
    itself, rather than derived from the content, is kept as ``metadata["segment_id"]``
    (unless its metadata has that key already).

    >>> footer = make_segment('All rights reserved.')
    >>> indexed = _indexed_segments('a', [footer] * 2) + _indexed_segments('b', [footer])
    >>> len({segment['id'] for segment in indexed})
    3
    """
    seen: Counter[str] = Counter()
    ids: list[str] = []
    for segment in segments:
        own_id = segment["id"]
        ids.append(sha256_hex(canonical_json([source_id, own_id, seen[own_id]])))
        seen[own_id] += 1
    new_id: dict[str, str] = {}
    for segment, index_id in zip(segments, ids):
        new_id.setdefault(segment["id"], index_id)

    def indexed(segment: Segment, index_id: str) -> Segment:
        own_id, metadata = segment["id"], dict(segment.get("metadata") or {})
        if own_id not in (
            segment_id(segment["text"]),
            segment_id(segment["text"], metadata),
        ):
            metadata.setdefault("segment_id", own_id)
        metadata[SEGMENT_ID_KEY] = own_id
        metadata[SEGMENT_COUNT_KEY] = len(segments)
        out: Segment = {**segment, "id": index_id, "metadata": metadata}
        if "parent_id" in segment:
            parent_id = segment["parent_id"]
            out["parent_id"] = new_id.get(parent_id, parent_id)
        return out

    return [indexed(segment, index_id) for segment, index_id in zip(segments, ids)]


def _drop_former_document(collection: Any, own_id: str, source_id: str) -> None:
    """Delete the document an earlier version of ``ef`` wrote for a segment of a source.

    It was stored under the segment's own id. When it is another source's document, it
    stays: it may be the only copy that source has.
    """
    if own_id not in collection:
        return
    metadata = getattr(collection[own_id], "metadata", None) or {}
    if metadata.get("source_id") == source_id and SEGMENT_ID_KEY not in metadata:
        del collection[own_id]


def _doc_metadata(
    segment: Segment, *, source_id: str, source_hash: str, config_hash: ConfigId
) -> dict[str, Any]:
    """Build the ``vd`` document metadata for ``segment`` — provenance + promoted fields."""
    meta = dict(segment.get("metadata") or {})
    meta["source_id"] = source_id
    meta["source_hash"] = source_hash
    meta["config_hash"] = config_hash
    for key in _PROMOTED_SEGMENT_FIELDS:
        value = segment.get(key)
        if value is not None:
            meta[key] = value
    return meta


def _hit_from_result(result: Mapping[str, Any]) -> SearchHit:
    """Rebuild a :class:`SearchHit` (segment + score + source) from a ``vd`` result."""
    meta = dict(result.get("metadata") or {})
    source_id = meta.pop("source_id", None)
    meta.pop("source_hash", None)
    meta.pop("config_hash", None)
    meta.pop(SEGMENT_ID_KEY, None)
    meta.pop(SEGMENT_COUNT_KEY, None)
    promoted = {k: meta.pop(k) for k in _PROMOTED_SEGMENT_FIELDS if k in meta}
    segment = make_segment(
        result["text"], id=result["id"], metadata=meta or None, **promoted
    )
    return SearchHit(segment=segment, score=float(result["score"]), source_id=source_id)


def _search_collection(
    collection: Any,
    embedder: Embedder,
    query: str | Iterable[float],
    *,
    limit: int,
    filter: Mapping[str, Any] | None,
) -> list[SearchHit]:
    """Embed ``query`` (if it is text) and search ``collection`` — return ranked hits."""
    if isinstance(query, str):
        query_vector = _as_floats(embedder([query], input_type="query")[0])
    else:  # a pre-computed query vector
        query_vector = _as_floats(query)
    results = collection.search(query_vector, limit=limit, filter=filter)
    return [_hit_from_result(result) for result in results]


# ---------------------------------------------------------------------------
# The thin facade — what `ingest` returns
# ---------------------------------------------------------------------------


class SearchableCorpus:
    """A ready-to-search view over one indexed config — the thin facade.

    What :func:`ingest` returns and what :meth:`SourceManager.searchable` hands
    out: a small, read-mostly object that knows just enough to answer a query —
    the ``vd`` collection holding the vectors and the :class:`~ef.embedders.Embedder`
    that embeds the query. It does **not** re-index; mutation, refresh and
    multi-config live on :class:`SourceManager`.

    Args:
        collection: the ``vd`` collection holding this config's vectors.
        embedder: the embedder — used to embed queries with ``input_type="query"``.
        config: the :class:`~ef.config.ConfigId` of the indexed pipeline, if known.

    >>> # built for you by ingest(); see the module docstring for a full example.
    """

    def __init__(
        self, collection: Any, embedder: Embedder, *, config: ConfigId | None = None
    ) -> None:
        self.collection = collection
        self.embedder = embedder
        self.config = config

    def search(
        self,
        query: str | Iterable[float],
        *,
        limit: int = 10,
        filter: Mapping[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Search the indexed corpus — return up to ``limit`` ranked :class:`SearchHit`\\ s.

        ``query`` is text (embedded with ``input_type="query"``) or an already
        computed query vector. ``filter`` is a ``vd`` metadata filter
        (MongoDB-style) — see :mod:`vd.filters`.
        """
        return _search_collection(
            self.collection, self.embedder, query, limit=limit, filter=filter
        )

    def retrieve(
        self,
        query: str | Iterable[float],
        *,
        limit: int = 10,
        filter: Mapping[str, Any] | None = None,
    ) -> list[Segment]:
        """Retrieve ranked :class:`~ef.segments.Segment`\\ s — the RAG-plug-in surface.

        The name an external RAG/agent framework reaches for. Where
        :meth:`search` returns scored :class:`SearchHit`\\ s (for inspecting the
        ranking), ``retrieve`` returns **plain segments** in rank order — clean
        context to hand to an LLM, with no ``ef``-specific type to learn (design
        notes §F5). ``ef`` returns the context; it does *not* synthesize answers.
        See :func:`hits_to_segments` for how the score is dropped and the
        ``source_id`` provenance is preserved in ``metadata["source"]``.

        >>> # idx.retrieve('a query') -> [{'text': ..., 'id': ..., 'metadata': ...}, ...]
        """
        return hits_to_segments(self.search(query, limit=limit, filter=filter))

    def __repr__(self) -> str:
        return f"<{type(self).__name__}: {len(self.collection)} segment(s) indexed>"


# ---------------------------------------------------------------------------
# The heavy facade — multi-config indexing
# ---------------------------------------------------------------------------


@dataclass
class _Config:
    """A registered config: its pipeline spec, its embedder, its ``vd`` collection.

    ``name`` is the one whose collection it is, when several names have this pipeline.
    ``lost`` has the name and the options of a collection that was being created again
    when the store failed: ``collection`` may not exist until that is done.
    ``whole`` says that the whole corpus went through :meth:`SourceManager.materialize`
    into this collection, also when that wrote nothing.
    """

    name: str
    pipeline: PipelineSpec
    embedder: Embedder
    collection: Any
    lost: tuple[str, dict[str, Any]] | None = None
    whole: bool = False


class SourceManager:
    """The heavy search facade — multi-config corpus indexing over one corpus.

    A :class:`SourceManager` holds a corpus, an :class:`~ef.artifact_graph.ArtifactGraph`
    and one or more **configs**. A config is a named segmenter+embedder pipeline
    (:class:`~ef.config.PipelineSpec`); :meth:`register_config` adds one,
    :meth:`materialize` runs the corpus through it into a ``vd`` collection, and
    :meth:`search` queries it. Because every artifact is content-addressed in
    the shared graph, two configs that share a step (e.g. the same segmenter)
    compute that step's artifacts **once** — config branching is free.

    The constructor optionally registers a ``"default"`` config: pass an
    ``embedder`` (and optionally a ``segmenter``) and it is registered eagerly;
    omit ``embedder`` to build every config explicitly via :meth:`register_config`.

    Args:
        corpus: the source corpus — coerced by :func:`~ef.corpus.as_corpus`
            (a mapping, a directory path, an iterable of sources, or ``None``).
        segmenter: the default config's segmenter — coerced by
            :func:`~ef.segmenter_adapters.as_segmenter` (``None`` → the recursive
            default). Used only when ``embedder`` is also given.
        embedder: the default config's embedder — coerced by
            :func:`~ef.embedder_adapters.as_embedder`. If given, a ``"default"``
            config is registered; if ``None``, no default config is registered.
        embedder_api_key: an optional API key for the default config's embedder
            — forwarded to a hosted-API adapter (``"openai:…"`` etc.) when the
            ``embedder`` is such a spec. The bring-your-own-key seam; ignored
            for key-less embedders. See :meth:`register_config`.
        store: where the vectors go. ``None`` → an in-memory ``vd`` backend; a
            ``vd`` client → collections are created on it; a ``vd`` collection →
            used directly (then only one config is supported); a backend-name
            string → ``vd.connect`` of that backend.
        cache: the :class:`~ef.artifact_graph.ArtifactGraph`'s value cache — any
            ``MutableMapping``; ``None`` → an in-RAM ``dict``.
        auto_refresh: when ``True``, the corpus is wrapped in a
            :class:`~ef.corpus.ChangeDetectingCorpus` and every edit made
            *through* it is incrementally re-indexed into each materialized
            config — the index stays live without an explicit
            :meth:`refresh`. :meth:`scan` then also picks up out-of-band edits.

    >>> import numpy as np
    >>> from ef import as_embedder
    >>> e1 = as_embedder(lambda ts: np.array([[len(t)] for t in ts], float), model_id='len@1')
    >>> sm = SourceManager(['hello', 'hi there'], embedder=e1)
    >>> report = sm.materialize()
    >>> report['segments']
    2
    >>> len(sm.search('hello')) >= 1
    True
    """

    def __init__(
        self,
        corpus: Any = None,
        *,
        segmenter: Any = None,
        embedder: Any = None,
        store: Any = None,
        cache: MutableMapping[ArtifactId, Any] | None = None,
        auto_refresh: bool = False,
        embedder_api_key: str | None = None,
    ) -> None:
        self.corpus = as_corpus(corpus)
        self.graph = ArtifactGraph(store=cache)
        self._client, self._explicit_collection = _open_store(store)
        self._configs: dict[ConfigId, _Config] = {}
        self._names: dict[str, ConfigId] = {}
        # by name: the configs it had before, whose documents its collection may hold
        self._replaced: dict[str, set[ConfigId]] = {}
        self._default_config: ConfigId | None = None
        #: Configs that have been materialized at least once — auto-refresh
        #: only touches these (a never-indexed config is filled by materialize).
        self._materialized: set[ConfigId] = set()
        self._auto_refresh = False
        if embedder is not None:
            self.register_config(
                "default",
                segmenter=segmenter,
                embedder=embedder,
                embedder_api_key=embedder_api_key,
            )
        if auto_refresh:
            self._enable_auto_refresh()

    # -- config registration ------------------------------------------------

    def register_config(
        self,
        name: str = "default",
        *,
        segmenter: Any = None,
        embedder: Any = None,
        embedder_api_key: str | None = None,
    ) -> ConfigId:
        """Register a named segmenter+embedder pipeline; return its :class:`~ef.config.ConfigId`.

        The segmenter and embedder are coerced through ``ef``'s DI seams
        (:func:`~ef.segmenter_adapters.as_segmenter` /
        :func:`~ef.embedder_adapters.as_embedder`; an absent ``embedder``
        defaults to :data:`DEFAULT_EMBEDDER`). Their ops are registered into the
        shared :class:`~ef.artifact_graph.ArtifactGraph` and a ``vd`` collection
        is created for the config. Registering a config does *not* index it —
        call :meth:`materialize`.

        ``embedder_api_key`` is the per-call bring-your-own-key seam: when given
        and ``embedder`` is a hosted-API provider spec (``"openai:…"`` etc.),
        the key is forwarded to that adapter instead of relying on a server
        environment variable. Ignored for key-less embedders.

        Re-registering the same ``name`` with another pipeline replaces it: the
        former config is forgotten, and :meth:`materialize` deletes its documents when
        it has written the new ones. Until then :meth:`diagnose` reports them as
        ``misconfigured``. Two configs that resolve to the same
        :class:`~ef.config.PipelineSpec` share one :class:`~ef.config.ConfigId`
        (and one collection).

        >>> import numpy as np
        >>> from ef import as_embedder
        >>> sm = SourceManager(['a', 'b'])
        >>> cid = sm.register_config(
        ...     'mini', embedder=as_embedder(
        ...         lambda ts: np.ones((len(ts), 2)), model_id='ones@2'))
        >>> len(cid)
        64
        """
        segmenter_obj = as_segmenter(segmenter)
        embedder_obj = _coerce_embedder(embedder, api_key=embedder_api_key)
        seg_spec, seg_fn = segment_step(segmenter_obj)
        emb_spec, emb_fn = embed_step(embedder_obj)
        pipeline = PipelineSpec(segment=seg_spec, embed=emb_spec)
        cid = config_id(pipeline)
        self.graph.register_op(seg_spec.op, seg_fn)
        self.graph.register_op(emb_spec.op, emb_fn)
        former_cid = self._names.get(name)
        if former_cid is not None:
            self._ready_config(former_cid)  # a lost collection keeps its options
        collection = self._collection_for(name, cid)
        self._names[name] = cid
        if former_cid is not None and former_cid != cid:
            try:
                self._leave(name, former_cid)
            except Exception:  # the store failed: the name keeps the config it had
                self._names[name] = former_cid
                raise
            replaced = self._replaced.setdefault(name, set())
            replaced.add(former_cid)
            replaced.discard(cid)
        self._configs[cid] = _Config(name, pipeline, embedder_obj, collection)
        if name == "default":
            self._default_config = cid
        return cid

    # -- materialization ----------------------------------------------------

    def materialize(
        self,
        config: str | ConfigId | None = None,
        *,
        sources: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Index the corpus through one config (or all) — corpus → segment → embed → ``vd``.

        For each source and each selected config: the source is added to the
        :class:`~ef.artifact_graph.ArtifactGraph` as a content-addressed leaf,
        its ``segment`` and ``embed`` artifacts are :meth:`~ef.artifact_graph.ArtifactGraph.materialize`\\ d
        (a cache hit if already computed — so a shared segment step runs once
        across configs), and every ``(segment, vector)`` pair is written into
        the config's ``vd`` collection. Idempotent: re-materializing rewrites
        identical documents. It does not look for documents to remove, such as those of
        a source that was renamed or of a line that is gone: :meth:`refresh` does.

        The exception is a config that replaced another under its name: the documents of
        that one are deleted, those of every source, when the new ones are written. An
        index that holds nothing else, and has vectors of another width, is created
        again, before the first new one; of its settings, the name and the metric stay,
        and a :meth:`searchable` taken before no longer reads it. Documents of a config
        that this manager never had under the name are left for :meth:`refresh`.

        Args:
            config: the config to index — a name, a :class:`~ef.config.ConfigId`,
                or ``None`` for *every* registered config.
            sources: an optional subset of source ids to index — ``None`` (the
                default) indexes the whole corpus. :meth:`refresh` uses this to
                re-index only the sources that changed; ids not in the corpus
                are skipped.

        Returns:
            a report ``dict`` with ``configs`` / ``sources`` / ``segments`` counts.
        """
        configs = (
            list(self._configs) if config is None else [self._resolve_config(config)]
        )
        source_ids = None if sources is None else tuple(sources)
        total_segments = 0
        for cid in configs:
            total_segments += self._materialize_config(
                cid, sources=source_ids, drop_replaced=True
            )
        return {
            "configs": len(configs),
            "sources": len(self.corpus) if source_ids is None else len(source_ids),
            "segments": total_segments,
        }

    def _materialize_config(
        self,
        cid: ConfigId,
        *,
        sources: Iterable[str] | None = None,
        drop_replaced: bool = False,
    ) -> int:
        """Index the corpus (or a ``sources`` subset) through config ``cid``.

        Returns the segment count written. Records ``cid`` as materialized so
        auto-refresh knows to keep it live.
        """
        cfg = self._ready_config(cid)
        replaced = self._replaced.get(cfg.name, set()) if drop_replaced else set()
        was_empty = not len(cfg.collection)
        written = 0
        for batch in self._source_batches(cfg.pipeline, sources):
            for entry, vectors in self._embedded(cfg.pipeline, batch):
                segments = _indexed_segments(entry.source_id, entry.segments)
                for own, segment, vector in zip(entry.segments, segments, vectors):
                    document = (segment, vector, entry.source_id, entry.leaf, cid)
                    try:
                        self._write_document(cfg.collection, *document)
                    except Exception:
                        if written or not self._wants_another_width(
                            cfg.collection, vector, disposable=replaced
                        ):
                            raise
                        self._recreate_collection(cfg)
                        was_empty = True
                        self._write_document(cfg.collection, *document)
                    if not was_empty:
                        _drop_former_document(
                            cfg.collection, own["id"], entry.source_id
                        )
                    written += 1
        if written and replaced:
            for doc_id, config_hash in _config_hashes(cfg.collection):
                if config_hash in replaced:
                    del cfg.collection[doc_id]
            del self._replaced[cfg.name]
        self._materialized.add(cid)
        cfg.whole = cfg.whole or sources is None
        return written

    def _source_batches(
        self, pipeline: PipelineSpec, sources: Iterable[str] | None
    ) -> Iterator[list[_SegmentedSource]]:
        """Segment the sources, and yield them in batches to embed and write.

        A batch stays within :data:`EMBED_BATCH_SEGMENTS` segments and
        :data:`EMBED_BATCH_CHARS` characters, except that a source is never split:
        a larger one is a batch of its own.
        """
        batch: list[_SegmentedSource] = []
        n_segments = n_chars = 0
        for source_id in self.corpus if sources is None else sources:
            if source_id not in self.corpus:
                continue  # a `sources` entry no longer in the corpus — skip
            entry = self._segmented(pipeline, source_id)
            entry_chars = sum(len(segment["text"]) for segment in entry.segments)
            if batch and (
                n_segments + len(entry.segments) > EMBED_BATCH_SEGMENTS
                or n_chars + entry_chars > EMBED_BATCH_CHARS
            ):
                yield batch
                batch, n_segments, n_chars = [], 0, 0
            batch.append(entry)
            n_segments += len(entry.segments)
            n_chars += entry_chars
        if batch:
            yield batch

    def _segmented(self, pipeline: PipelineSpec, source_id: str) -> _SegmentedSource:
        """Add one source and its two artifacts to the graph, and segment it.

        The segments (and the vectors, when they are cached) are kept with the entry:
        a ``cache`` that evicts may not hold them any more when the batch is written.
        """
        source = self.corpus[source_id]
        leaf = content_hash(source)
        self.graph.put(leaf, source)
        seg_aid = self.graph.add(
            producer_spec(
                pipeline.segment.op,
                leaf,
                op_version=pipeline.segment.op_version,
                **pipeline.segment.params,
            )
        )
        emb_aid = self.graph.add(
            producer_spec(
                pipeline.embed.op,
                seg_aid,
                op_version=pipeline.embed.op_version,
                **pipeline.embed.params,
            )
        )
        segments = self.graph.materialize(seg_aid)
        vectors = self.graph.store[emb_aid] if emb_aid in self.graph.store else None
        return _SegmentedSource(str(source_id), leaf, emb_aid, segments, vectors)

    def _embedded(
        self, pipeline: PipelineSpec, batch: list[_SegmentedSource]
    ) -> Iterator[tuple[_SegmentedSource, Any]]:
        """Yield each entry of ``batch`` with its vectors, embedding what is not cached.

        The segments of several sources are embedded in one call: many short documents
        then cost a few requests, not thousands. When that call fails, each source is
        embedded by itself, so the ones before the source at fault are still written.
        """
        embed_op = self.graph.ops[pipeline.embed.op]
        params = dict(pipeline.embed.params)

        def embed(segments: list[Segment]) -> Any:
            vectors = embed_op(segments, **params)
            if segments and len(vectors) != len(segments):
                raise EmbedderError(
                    f"The embedder returned {len(vectors)} vectors "
                    f"for {len(segments)} texts"
                )
            return vectors

        def embed_together(pending: Mapping[ArtifactId, list[Segment]]) -> None:
            vectors = embed([seg for segments in pending.values() for seg in segments])
            start = 0
            for artifact, segments in pending.items():
                stop = start + len(segments)
                # a copy: a cached source must not keep the whole batch in memory
                keep(artifact, np.array(vectors[start:stop]))
                start = stop

        def keep(artifact: ArtifactId, vectors: Any) -> None:
            done[artifact] = self.graph.store[artifact] = vectors

        done: dict[ArtifactId, Any] = {
            e.artifact: e.vectors for e in batch if e.vectors is not None
        }
        pending = {
            e.artifact: e.segments
            for e in batch
            if e.segments and e.artifact not in done
        }
        if len(pending) > 1:
            with suppress(Exception):  # what is wrong is raised again below
                embed_together(pending)
        for entry in batch:
            if entry.artifact not in done:
                keep(entry.artifact, embed(entry.segments))
            yield entry, done[entry.artifact]

    @staticmethod
    def _write_document(
        collection: Any,
        segment: Segment,
        vector: Any,
        source_id: str,
        source_hash: str,
        config_hash: ConfigId,
    ) -> None:
        """Write one ``(segment, vector)`` pair into ``collection`` as a ``vd`` document."""
        from vd import Document

        metadata = _doc_metadata(
            segment,
            source_id=source_id,
            source_hash=source_hash,
            config_hash=config_hash,
        )
        collection[segment["id"]] = Document(
            id=segment["id"],
            text=segment["text"],
            vector=_as_floats(vector),
            metadata=metadata,
        )

    # -- refresh & diagnostics ----------------------------------------------

    def diagnose(self, config: str | ConfigId | None = None) -> StalenessReport:
        """Report how far one config's index has drifted from the corpus.

        Computes the four staleness conditions — ``orphan`` / ``missing`` /
        ``stale`` / ``misconfigured`` — by comparing the config's ``vd``
        collection against the current corpus (see :mod:`ef.diagnostics`).
        Read-only: it changes no document (a collection that the store lost while it
        was created again is created, empty). :meth:`refresh` acts on the result.

        >>> sm = SourceManager({'a': 'alpha', 'b': 'beta'}, embedder='hashing')
        >>> _ = sm.materialize()
        >>> bool(sm.diagnose())                  # freshly indexed — in sync
        False
        >>> sm.corpus['a'] = 'alpha rewritten'
        >>> sm.diagnose().stale
        ('a',)
        """
        cid = self._resolve_config(config)
        cfg = self._ready_config(cid)
        # `diagnose` here is the module-level function from ef.diagnostics.
        return diagnose(self.corpus, cfg.collection, cid)

    def refresh(
        self,
        config: str | ConfigId | None = None,
        *,
        sources: Iterable[str] | None = None,
        mode: RefreshMode = "full",
    ) -> RefreshReport:
        """Re-sync one config's ``vd`` index with the current corpus.

        The explicit-refresh entry point. It :meth:`diagnose`\\ s the config,
        turns the staleness report into a :class:`~ef.refresh.RefreshPlan` for
        the chosen ``mode`` (:func:`~ef.refresh.plan_refresh`), deletes the
        stale/orphan documents, re-:meth:`materialize`\\ s what changed, and
        prunes the dead leaves out of the :class:`~ef.artifact_graph.ArtifactGraph`.
        Because it re-reads and re-hashes the corpus, it catches out-of-band
        edits without any change-detection wrapper.

        Args:
            config: the config to refresh (name / id / ``None`` for the default
                or sole config).
            sources: an optional subset of source ids to refresh — sources
                outside it are left untouched. Pair it with ``mode='scoped_full'``
                (or ``'incremental'``); ``'full'`` rejects it.
            mode: one of :data:`~ef.refresh.REFRESH_MODES` — ``'none'`` (index
                new/changed content, delete nothing), ``'incremental'`` (also
                replace changed sources), ``'full'`` (also delete orphans — the
                corpus is authoritative), ``'scoped_full'`` (``full`` over the
                ``sources`` subset). Default ``'full'``.

        Returns:
            a :class:`~ef.refresh.RefreshReport`.

        >>> sm = SourceManager({'a': 'alpha text', 'b': 'beta text'}, embedder='hashing')
        >>> _ = sm.materialize()
        >>> sm.corpus['b'] = 'beta rewritten'        # edit
        >>> sm.corpus['c'] = 'gamma text'            # add
        >>> del sm.corpus['a']                       # delete
        >>> report = sm.refresh()
        >>> report.added, report.modified, report.deleted
        (('c',), ('b',), ('a',))
        >>> bool(sm.diagnose())                      # in sync again
        False
        """
        if mode == "full" and sources is not None:
            raise ValueError(
                "full mode refreshes the whole corpus; pass mode='scoped_full' "
                "to refresh a subset of sources."
            )
        cid = self._resolve_config(config)
        cfg = self._ready_config(cid)
        report = diagnose(self.corpus, cfg.collection, cid)
        indexed = indexed_state(cfg.collection)
        plan = plan_refresh(report, mode=mode, scope=sources)

        documents_removed = delete_source_documents(
            cfg.collection, indexed, plan.to_delete
        )
        documents_written = 0
        if plan.to_materialize:
            documents_written = self._materialize_config(
                cid, sources=plan.to_materialize
            )
        artifacts_removed = prune_dead_leaves(self.graph, self._live_leaves())

        materialized = set(plan.to_materialize)
        return RefreshReport(
            config=cid,
            mode=mode,
            added=tuple(sorted(set(report.missing) & materialized)),
            modified=tuple(sorted(set(report.needs_reindexing) & materialized)),
            deleted=tuple(sorted(set(report.orphan) & set(plan.to_delete))),
            unchanged=report.fresh,
            documents_written=documents_written,
            documents_removed=documents_removed,
            artifacts_removed=artifacts_removed,
        )

    def rebuild(self, config: str | ConfigId | None = None) -> RefreshReport:
        """Drop one config's index entirely and re-index the whole corpus.

        The heavy hammer: every document in the config's ``vd`` collection is
        deleted, then the whole corpus is re-:meth:`materialize`\\ d from
        scratch. Use it to recover from a config whose ``vd`` documents were
        produced by an earlier pipeline (every source ``misconfigured``), or
        whenever a guaranteed-clean index is wanted over the surgical
        :meth:`refresh`. Every source is reported as ``added`` — the collection
        was emptied and rebuilt.

        Returns:
            a :class:`~ef.refresh.RefreshReport`.
        """
        cid = self._resolve_config(config)
        cfg = self._ready_config(cid)
        documents_removed = 0
        for doc_id in list(cfg.collection):
            del cfg.collection[doc_id]
            documents_removed += 1
        documents_written = self._materialize_config(cid)
        artifacts_removed = prune_dead_leaves(self.graph, self._live_leaves())
        return RefreshReport(
            config=cid,
            mode="full",
            added=tuple(sorted(str(s) for s in self.corpus)),
            documents_written=documents_written,
            documents_removed=documents_removed,
            artifacts_removed=artifacts_removed,
        )

    def gc_orphans(self, config: str | ConfigId | None = None) -> int:
        """Delete the documents of sources that left the corpus — return the count.

        The garbage-collection slice of :meth:`refresh`: it removes only
        **orphan** documents (a source gone from the corpus) and prunes the
        dead leaves out of the :class:`~ef.artifact_graph.ArtifactGraph`,
        touching nothing else. ``gc_orphans()`` is the orphan-deletion half of
        ``refresh(mode='full')``.
        """
        cid = self._resolve_config(config)
        cfg = self._ready_config(cid)
        report = diagnose(self.corpus, cfg.collection, cid)
        indexed = indexed_state(cfg.collection)
        removed = delete_source_documents(cfg.collection, indexed, report.orphan)
        prune_dead_leaves(self.graph, self._live_leaves())
        return removed

    def lineage(self, key: ArtifactId) -> frozenset[ArtifactId]:
        """The artifacts ``key`` was produced from — its provenance.

        A thin pass-through to :meth:`ArtifactGraph.ancestors
        <ef.artifact_graph.ArtifactGraph.ancestors>`: "what produced this
        vector / segment?". The leaves of the returned set are the source
        content hashes the artifact ultimately derives from.
        """
        return self.graph.ancestors(key)

    def scan(self) -> CorpusDiff:
        """Re-scan the corpus for out-of-band edits — needs ``auto_refresh=True``.

        Picks up changes made to the backing store *directly* (a file edited on
        disk, an S3 object replaced) rather than through the corpus wrapper.
        When the manager was built with ``auto_refresh=True`` the corpus is a
        :class:`~ef.corpus.ChangeDetectingCorpus`; this calls its
        :meth:`~ef.corpus.ChangeDetectingCorpus.scan`, which fires a
        :class:`~ef.corpus.ChangeEvent` per drift — each one auto-applied to
        every materialized config. Returns the :class:`~ef.corpus.CorpusDiff`.

        For a large bulk of out-of-band edits, prefer :meth:`refresh` (one
        corpus pass) over ``scan`` (one collection pass per changed source).

        Raises:
            TypeError: if the corpus is not change-detecting (the manager was
                not built with ``auto_refresh=True``).
        """
        if not isinstance(self.corpus, ChangeDetectingCorpus):
            raise TypeError(
                "scan() needs a change-detecting corpus — construct the "
                "SourceManager with auto_refresh=True."
            )
        return self.corpus.scan()

    # -- querying -----------------------------------------------------------

    def search(
        self,
        query: str | Iterable[float],
        *,
        config: str | ConfigId | None = None,
        limit: int = 10,
        filter: Mapping[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Search one config's index — return up to ``limit`` ranked :class:`SearchHit`\\ s.

        ``config`` selects which config to query (a name / :class:`~ef.config.ConfigId`,
        or ``None`` for the default or sole config). ``query`` is text or a
        pre-computed query vector; ``filter`` is a ``vd`` metadata filter.
        """
        cid = self._resolve_config(config)
        cfg = self._ready_config(cid)
        return _search_collection(
            cfg.collection, cfg.embedder, query, limit=limit, filter=filter
        )

    def retrieve(
        self,
        query: str | Iterable[float],
        *,
        config: str | ConfigId | None = None,
        limit: int = 10,
        filter: Mapping[str, Any] | None = None,
    ) -> list[Segment]:
        """Retrieve ranked :class:`~ef.segments.Segment`\\ s — the RAG-plug-in surface.

        The :class:`SourceManager` counterpart of
        :meth:`SearchableCorpus.retrieve`: plain segments in rank order, the
        clean context shape an external RAG/agent framework consumes (``ef``
        does not synthesize answers). :meth:`search` is the scored counterpart.
        """
        return hits_to_segments(
            self.search(query, config=config, limit=limit, filter=filter)
        )

    def searchable(self, config: str | ConfigId | None = None) -> SearchableCorpus:
        """Return a thin :class:`SearchableCorpus` bound to one config's index."""
        cid = self._resolve_config(config)
        cfg = self._ready_config(cid)
        return SearchableCorpus(cfg.collection, cfg.embedder, config=cid)

    # -- introspection ------------------------------------------------------

    @property
    def configs(self) -> dict[str, ConfigId]:
        """The registered configs as a ``{name: config_id}`` mapping."""
        return dict(self._names)

    def pipeline(self, config: str | ConfigId | None = None) -> PipelineSpec:
        """The :class:`~ef.config.PipelineSpec` of a registered config."""
        return self._configs[self._resolve_config(config)].pipeline

    def __repr__(self) -> str:
        return (
            f"<{type(self).__name__}: {len(self.corpus)} source(s), "
            f"{len(self._configs)} config(s), {len(self.graph)} artifact(s)>"
        )

    # -- internals ----------------------------------------------------------

    def _live_leaves(self) -> set[ArtifactId]:
        """The content hashes of every current corpus source — the live graph leaves."""
        return {content_hash(self.corpus[source_id]) for source_id in self.corpus}

    def _enable_auto_refresh(self) -> None:
        """Wrap the corpus for change detection and wire incremental auto-refresh.

        Called from ``__init__`` when ``auto_refresh=True``. If the corpus is
        already a :class:`~ef.corpus.ChangeDetectingCorpus`, its ``on_change``
        is *chained* (the existing callback still fires); otherwise the corpus
        is wrapped in a fresh one. The handler is :func:`~ef.refresh.refresh_on_change`.
        """
        handler = refresh_on_change(self)
        if isinstance(self.corpus, ChangeDetectingCorpus):
            previous = self.corpus.on_change

            def chained(event: ChangeEvent) -> None:
                previous(event)
                handler(event)

            self.corpus.on_change = chained
        else:
            self.corpus = ChangeDetectingCorpus(self.corpus, on_change=handler)
        self._auto_refresh = True

    def _apply_change(self, event: ChangeEvent) -> None:
        """Incrementally re-index one corpus change across every materialized config.

        The per-event worker behind :func:`~ef.refresh.refresh_on_change` (the
        ``auto_refresh=True`` seam). An ``added`` source is indexed, a
        ``modified`` one is replaced (delete-then-index), a ``deleted`` one is
        removed; a now-dead leaf is then cascaded out of the graph. An index that holds
        only documents of a config that this one replaced waits until :meth:`materialize`
        has gone through the whole corpus, except for a deletion. When that wrote nothing,
        the first source that comes replaces those documents.
        """
        for cid in list(self._materialized):
            if cid not in self._configs:  # dropped since it was materialized
                continue
            cfg = self._ready_config(cid)
            if event.kind != "deleted" and self._waits(cfg):
                continue
            if event.kind in ("modified", "deleted"):
                self._delete_source_from_collection(cfg.collection, event.source_id)
            if event.kind in ("added", "modified") and event.source_id in self.corpus:
                self._materialize_config(
                    cid, sources=[event.source_id], drop_replaced=cfg.whole
                )
        if event.kind in ("modified", "deleted") and event.old_hash:
            if event.old_hash not in self._live_leaves():
                self.graph.delete_cascade(event.old_hash)

    def _waits(self, cfg: _Config) -> bool:
        """Whether the index of ``cfg`` holds nothing but what ``materialize`` will replace."""
        replaced = self._replaced.get(cfg.name)
        if cfg.whole or not replaced or not len(cfg.collection):
            return False
        return all(
            config_hash in replaced for _, config_hash in _config_hashes(cfg.collection)
        )

    @staticmethod
    def _delete_source_from_collection(collection: Any, source_id: str) -> int:
        """Delete every document in ``collection`` whose ``source_id`` matches."""
        removed = 0
        for doc_id in list(collection):
            document = collection[doc_id]
            metadata = getattr(document, "metadata", None) or {}
            if metadata.get("source_id") == source_id:
                del collection[doc_id]
                removed += 1
        return removed

    def _resolve_config(self, config: str | ConfigId | None) -> ConfigId:
        """Resolve a config name / id / ``None`` to a registered :class:`~ef.config.ConfigId`."""
        if not self._configs:
            raise ValueError(
                "No config registered. Pass an `embedder` to SourceManager(...) "
                "or call register_config(...) before materializing/searching."
            )
        if config is None:
            if self._default_config is not None:
                return self._default_config
            if len(self._configs) == 1:
                return next(iter(self._configs))
            raise ValueError(
                f"Several configs are registered ({sorted(self._names)}); "
                f"pass config= to choose one."
            )
        if config in self._configs:
            return config  # already a ConfigId
        if config in self._names:
            return self._names[config]
        raise KeyError(f"Unknown config {config!r}. Registered: {sorted(self._names)}.")

    def _leave(self, name: str, cid: ConfigId) -> None:
        """``name`` has another config now: forget ``cid``, unless another name has it.

        That other name then gets its own collection, since ``name`` keeps the one it had.
        """
        others = [n for n, named_cid in self._names.items() if named_cid == cid]
        if not others:
            del self._configs[cid]
        elif self._configs[cid].name == name:
            other = others[-1]
            self._configs[cid] = replace(
                self._configs[cid],
                name=other,
                collection=self._collection_for(other, cid),
                whole=False,
            )

    def _wants_another_width(
        self, collection: Any, vector: Any, *, disposable: set[ConfigId]
    ) -> bool:
        """Whether ``collection`` refuses the width of ``vector``, and may be created again.

        It may when it is ours and holds only documents of the ``disposable`` configs. A
        document with nothing but a plain vector of that width tells a refused width from
        any other error, such as a value that the collection does not take.
        """
        from vd import Document

        width = len(_as_floats(vector))
        if (
            not width
            or self._client is None
            or any(
                config_hash not in disposable
                for _, config_hash in _config_hashes(collection)
            )
        ):
            return False
        probe = Document(
            id="ef-probe", text="", vector=[1.0] * width, metadata={"probe": True}
        )
        try:
            collection[probe.id] = probe
        except Exception:
            return True
        del collection[probe.id]
        return False

    def _recreate_collection(self, cfg: _Config) -> None:
        """Create a config's collection again, empty, so that it takes any width.

        When the store fails in between, the next use of the config goes on from there.
        """
        name = cfg.collection.name
        metric = getattr(cfg.collection, "metric", None)
        cfg.lost = name, {} if metric is None else {"metric": metric}
        self._client.delete_collection(name)
        self._ready(cfg)

    def _ready_config(self, cid: ConfigId) -> _Config:
        """The config ``cid``, with a collection that exists."""
        return self._ready(self._configs[cid])

    def _ready(self, cfg: _Config) -> _Config:
        """``cfg``, once a collection that was lost is there again."""
        if cfg.lost is not None:
            name, options = cfg.lost
            try:
                cfg.collection = self._client.get_collection(name)
            except KeyError:
                cfg.collection = self._client.create_collection(name, **options)
            cfg.lost = None
        return cfg

    def _collection_for(self, name: str, cid: ConfigId) -> Any:
        """Get or create the ``vd`` collection backing config ``cid``."""
        if self._explicit_collection is not None:
            if self._configs and cid not in self._configs:
                raise ValueError(
                    "This SourceManager was given an explicit `vd` collection, "
                    "which holds one config's vectors; register only one config "
                    "(or pass a `vd` client / store= to branch configs)."
                )
            return self._explicit_collection
        collection_name = _collection_name(name)
        for existing_name in (collection_name, f"ef:{name}"):  # the second: up to 0.1.x
            try:
                return self._client.get_collection(existing_name)
            except KeyError:
                pass
        return self._client.create_collection(collection_name)


def _config_hashes(collection: Any) -> Iterator[tuple[str, ConfigId | None]]:
    """Each document id of ``collection``, with the config that its document records."""
    for doc_id in list(collection):
        metadata = getattr(collection[doc_id], "metadata", None) or {}
        yield doc_id, metadata.get("config_hash")


def _collection_name(config_name: str) -> str:
    """The ``vd`` collection name of a config — one that every backend accepts.

    Lowercase ASCII letters, digits and single underscores, starting and ending with
    a letter or digit. A name that has to be changed for that gets a digest of the
    original, so two configs never share a collection.

    >>> _collection_name('default')
    'ef_default'
    >>> _collection_name('my config').startswith('ef_my_config_')
    True
    >>> _collection_name('my config') == _collection_name('my-config')
    False
    """
    stem = re.sub(r"[^a-z0-9]+", "_", config_name.lower()).strip("_")
    stem = stem[:_MAX_STEM_LENGTH].strip("_")
    if not stem or stem != config_name:
        stem = f"{stem}_{sha256_hex(config_name)[:8]}".lstrip("_")
    return f"ef_{stem}"


def _open_store(store: Any) -> tuple[Any, Any]:
    """Resolve a ``store`` argument into a ``(vd_client, explicit_collection)`` pair.

    Exactly one of the two is non-``None``: a client (collections are created on
    demand, one per config) or a single pre-made collection.

    ``ef`` always supplies vectors to ``vd`` itself (documents carry a vector on
    write; searches pass a pre-computed query vector), so ``vd`` is connected
    *without* an embedder. In that vector-only mode ``vd`` fails loud if text
    ever reaches it without a vector — exactly the safety ``ef`` wants.
    """
    if store is None or isinstance(store, str):
        import vd

        client = vd.connect(store or "memory")
        return client, None
    if hasattr(store, "create_collection"):  # a vd client
        return store, None
    if hasattr(store, "search") and hasattr(store, "__setitem__"):  # a vd collection
        return None, store
    raise TypeError(
        f"Cannot interpret {store!r} as a vector store. Pass None, a backend-name "
        f"string, a vd client, or a vd collection."
    )


# ---------------------------------------------------------------------------
# The one-shot light path
# ---------------------------------------------------------------------------


def ingest(
    sources: Any,
    *,
    segmenter: Any = None,
    embedder: Any = None,
    store: Any = None,
    cache: MutableMapping[ArtifactId, Any] | None = None,
) -> SearchableCorpus:
    """Index ``sources`` and return a ready-to-search :class:`SearchableCorpus` — one call.

    The light path: corpus in, ``search``-ready object out, every component
    defaulted. ``ingest(['a', 'b', 'c']).search('query')`` is the whole story.
    It builds a single-config :class:`SourceManager`, :meth:`~SourceManager.materialize`\\ s
    it, and hands back the thin :class:`SearchableCorpus`.

    Args:
        sources: the corpus — coerced by :func:`~ef.corpus.as_corpus` (a mapping,
            a directory path, an iterable of strings/mappings, or ``None``).
        segmenter: the segmenter — :func:`~ef.segmenter_adapters.as_segmenter`
            coerces it (``None`` → the recursive default).
        embedder: the embedder — :func:`~ef.embedder_adapters.as_embedder`
            coerces it; ``None`` → :data:`DEFAULT_EMBEDDER`, the dependency-free
            :class:`~ef.embedders.HashingEmbedder` (so this call needs nothing
            beyond ``pip install ef``). Pass an explicit embedder — e.g.
            ``"st:all-MiniLM-L6-v2"`` — for neural semantic quality.
        store: the vector store — ``None`` → an in-memory ``vd`` backend. See
            :class:`SourceManager` for the other accepted forms.
        cache: the artifact-graph value cache — any ``MutableMapping``.

    Returns:
        a :class:`SearchableCorpus` over the freshly indexed corpus.

    See the module docstring for a complete offline example.
    """
    # The light path always indexes, so it always needs a concrete embedder —
    # resolve ``None`` to :data:`DEFAULT_EMBEDDER` here rather than relying on
    # ``SourceManager``, which deliberately registers *no* config when given no
    # embedder (its explicit multi-config mode).
    manager = SourceManager(
        sources,
        segmenter=segmenter,
        embedder=_coerce_embedder(embedder),
        store=store,
        cache=cache,
    )
    manager.materialize()
    return manager.searchable()
