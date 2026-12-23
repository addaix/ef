"""Identities that follow the settings, bounded overlap, collection names, retries and
batched embedding. Offline: toy embedders, ``vd``'s memory backend, a local HTTP server.
"""

import os
import re
import ssl
import subprocess
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

from array import array
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import vd

from ef import SourceManager, as_embedder, as_segmenter
from ef import source_manager as sm_module
from ef.embedder_adapters import _post_json, http_embedder
from ef.embedder_wrappers import (
    CachedEmbedder,
    InstructionEmbedder,
    MultiEmbedder,
    NormalizingEmbedder,
    RetryingEmbedder,
    _default_is_retryable,
)
from ef.embedders import BaseEmbedder, EmbedderError, FunctionEmbedder
from ef.ops import embedder_identity, segmenter_identity
from ef.segmenters import (
    FunctionSegmenter,
    RecursiveCharacterSegmenter,
    hierarchical,
    line_segmenter,
    materialise,
    with_overlap,
)
from ef.source_manager import _collection_name


def _recursive(size, overlap=0):
    return RecursiveCharacterSegmenter(chunk_size=size, chunk_overlap=overlap)


def _words(text):
    return text.split()


def _raw(value=3.0, model_id="raw@2"):
    return FunctionEmbedder(lambda ts: np.full((len(ts), 2), value), model_id=model_id)


def _by_length(text):
    return "short" if len(text) < 4 else "long"


def _by_length_than(limit, text):
    return "short" if len(text) < limit else "long"


def _words_of(size, text):
    return [w for w in text.split() if len(w) >= size]


class _Every:
    """A callable object whose ``repr`` says nothing of its setting."""

    def __init__(self, size):
        self.size, self.itself = size, self

    def __call__(self, text):
        return [text[i : i + self.size] for i in range(0, len(text), self.size)]


def _by_first_letter(text):
    return "short" if text[0] == "a" else "long"


# --- segmenter identity ---------------------------------------------------------


def test_every_segmenter_setting_changes_the_identity():
    segmenters = [
        _recursive(8),
        _recursive(8, 2),
        line_segmenter,
        with_overlap(_recursive(8), 5),
        with_overlap(_recursive(8), 6),
        with_overlap(_recursive(9), 5),
        with_overlap(with_overlap(_recursive(8), 5), 5),
        with_overlap(_recursive(8), 5, count_tokens=len, tokenizer="chars"),
        hierarchical([_recursive(8)]),
        hierarchical([_recursive(8), line_segmenter]),
        hierarchical([line_segmenter, _recursive(8)]),
        FunctionSegmenter(_words),
        FunctionSegmenter(_words, pass_doc=True),
        FunctionSegmenter(_words, count_tokens=None),
        FunctionSegmenter(_words, count_tokens=len, tokenizer="chars"),
        # a counter given without its name
        RecursiveCharacterSegmenter(chunk_size=8, chunk_overlap=0, count_tokens=len),
        with_overlap(_recursive(8), 5, count_tokens=len),
        FunctionSegmenter(_words, count_tokens=len),
        with_overlap(partial(_words_of, 3), 5),
        with_overlap(partial(_words_of, 9), 5),
        FunctionSegmenter(partial(_words_of, 3)),
        FunctionSegmenter(partial(_words_of, 9)),
        FunctionSegmenter(_Every(3)),
        FunctionSegmenter(_Every(9)),
        FunctionSegmenter(partial(_words_of, _Every(3))),
        FunctionSegmenter(partial(_words_of, _Every(9))),
        FunctionSegmenter(_words, count_tokens=_Every(3)),
        FunctionSegmenter(_words, count_tokens=_Every(9)),
    ]
    identities = [segmenter_identity(s) for s in segmenters]
    assert len(set(identities)) == len(identities)


def test_the_same_settings_give_the_same_identity():
    def build():
        return hierarchical([with_overlap(_recursive(8), 5), "lines"])

    assert segmenter_identity(build()) == segmenter_identity(build())


def test_materialise_keeps_the_identity():
    segmenter = with_overlap(_recursive(8), 5)
    assert segmenter_identity(materialise(segmenter)) == segmenter_identity(segmenter)


def test_changing_the_overlap_reindexes_with_a_shared_cache():
    cache: dict = {}
    corpus = {"doc": "one two three four five six"}

    def texts(n_chars):
        sm = SourceManager(corpus, cache=cache)
        sm.register_config(segmenter=with_overlap(_recursive(3), n_chars))
        sm.materialize()
        return {h.segment["text"] for h in sm.search("one", limit=10)}

    assert texts(0) != texts(8)


# --- embedder identity ----------------------------------------------------------


def test_a_normalizing_embedder_has_its_own_identity():
    raw = _raw()
    normalized = NormalizingEmbedder(raw)
    assert embedder_identity(normalized) != embedder_identity(raw)
    # also inside other wrappers, on either side
    assert embedder_identity(CachedEmbedder(normalized, {})) != embedder_identity(
        CachedEmbedder(raw, {})
    )
    instructed = InstructionEmbedder(raw, query_instruction="q: ")
    assert embedder_identity(NormalizingEmbedder(instructed)) != embedder_identity(
        instructed
    )


def test_normalizing_what_is_normalized_changes_nothing():
    unit = FunctionEmbedder(
        lambda ts: np.ones((len(ts), 1)), model_id="unit@1", normalized=True
    )
    assert embedder_identity(NormalizingEmbedder(unit)) == "unit@1"


def test_every_routing_setting_changes_the_model_id():
    a, b = _raw(1.0, "a@2"), _raw(2.0, "b@2")
    routed = [
        MultiEmbedder({"short": a, "long": b}, _by_length),
        MultiEmbedder({"short": b, "long": a}, _by_length),
        MultiEmbedder({"short": a, "long": b}, _by_first_letter),
        MultiEmbedder({"short": a}, _by_length, default=b),
        MultiEmbedder({"long": b}, _by_length, default=a),
        MultiEmbedder({"short": NormalizingEmbedder(a), "long": b}, _by_length),
        MultiEmbedder({1: a, "long": b}, _by_length),
        MultiEmbedder({"1": a, "long": b}, _by_length),
        MultiEmbedder({"short": a, "long": b}, partial(_by_length_than, 3)),
        MultiEmbedder({"short": a, "long": b}, partial(_by_length_than, 9)),
    ]
    assert len({m.model_id for m in routed}) == len(routed)
    same = MultiEmbedder({"long": b, "short": a}, _by_length)
    assert same.model_id == routed[0].model_id


def test_an_identity_holds_no_memory_address():
    class Route:
        def __call__(self, text):
            return "short"

    for predicate in (partial(_by_length_than, 3), Route()):
        model_id = MultiEmbedder({"short": _raw()}, predicate).model_id
        assert "0x" not in model_id
    stops = {"the", "of", "and", "a", "to"}
    for function in (partial(_words_of, stops=stops), _Every(3)):
        assert "0x" not in segmenter_identity(FunctionSegmenter(function))
    ordered = partial(_words_of, stops=set(sorted(stops)))
    same = [FunctionSegmenter(f) for f in (partial(_words_of, stops=stops), ordered)]
    assert len({segmenter_identity(s) for s in same}) == 1


# --- overlap --------------------------------------------------------------------


def _chunks(piece_sizes, *, size, overlap):
    """Chunk a text whose lines have the given sizes (one token a character)."""
    text = "\n".join(chr(97 + i) * n for i, n in enumerate(piece_sizes))
    segmenter = RecursiveCharacterSegmenter(
        chunk_size=size, chunk_overlap=overlap, separators=["\n"], count_tokens=len
    )
    return [s["text"] for s in segmenter(text)]


def test_a_last_piece_larger_than_the_overlap_is_not_repeated():
    chunks = _chunks([100, 400, 300], size=512, overlap=64)
    assert [len(c) for c in chunks] == [100 + 1 + 400, 300]


def test_a_last_piece_that_fits_the_overlap_is_repeated():
    chunks = _chunks([400, 60, 300], size=512, overlap=64)
    assert [len(c) for c in chunks] == [400 + 1 + 60, 60 + 1 + 300]


def test_the_overlap_gives_way_to_a_next_piece_that_needs_the_room():
    chunks = _chunks([400, 60, 500], size=512, overlap=64)
    assert [len(c) for c in chunks] == [400 + 1 + 60, 500]


# --- collection names -----------------------------------------------------------


def test_collection_names_are_portable_and_distinct():
    names = [
        "default", "my config", "my-config", "my_config", "My_config", "a:b", "x_",
        "_x", "a__b", "日本", "", "é", "long" * 20, "long" * 21, "a_b_c_d_e_f_g_h_i_j_k",
    ]  # fmt: skip
    collection_names = [_collection_name(n) for n in names]
    assert len(set(collection_names)) == len(names)
    for name in collection_names:
        assert re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", name)
        assert len(name.replace("_", "--")) <= 45


def test_a_collection_is_created_under_the_new_name():
    client = vd.connect("memory")
    SourceManager({"a": "alpha"}, embedder="hashing", store=client).materialize()
    assert list(client.list_collections()) == ["ef_default"]


def test_an_index_stored_under_the_former_name_is_still_used():
    client = vd.connect("memory")
    former = client.create_collection("ef:default")
    sm = SourceManager({"a": "alpha"}, embedder="hashing", store=client)
    sm.materialize()
    assert list(client.list_collections()) == ["ef:default"]
    assert len(former) == 1


def test_chroma_accepts_the_name():
    pytest.importorskip("chromadb")
    client = vd.connect("chroma")
    sm = SourceManager({"a": "alpha"}, store=client)
    sm.register_config("ef identity test", embedder="hashing")
    try:
        assert sm.materialize()["segments"] == 1
    finally:
        client.delete_collection(_collection_name("ef identity test"))


# --- retries --------------------------------------------------------------------


@pytest.fixture
def server():
    """A local HTTP server that answers with the statuses it is given, then 200."""
    statuses: list[int] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status = statuses.pop(0) if statuses else 200
            body = b"[[1.0, 2.0]]"
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/", statuses
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _rest_embedder(url):
    def embed(texts):
        return np.array(_post_json(url, {"texts": texts}, headers={}, timeout=5))

    return FunctionEmbedder(embed, model_id="rest@2")


@pytest.mark.parametrize("build", [_rest_embedder, http_embedder])
@pytest.mark.parametrize("status, attempts", [(429, 2), (503, 2), (400, 1), (401, 1)])
def test_a_busy_service_is_retried_and_a_bad_request_is_not(
    server, build, status, attempts
):
    url, statuses = server
    statuses.append(status)
    waits: list = []
    embedder = RetryingEmbedder(build(url), sleep=waits.append)
    if attempts == 1:
        with pytest.raises((EmbedderError, urllib.error.HTTPError)):
            embedder(["x"])
    else:
        assert embedder(["x"]).tolist() == [[1.0, 2.0]]
    assert len(waits) == attempts - 1


def test_the_error_carries_the_status(server):
    url, statuses = server
    statuses.append(429)
    with pytest.raises(EmbedderError, match="HTTP 429") as caught:
        _post_json(url, {}, headers={}, timeout=5)
    assert caught.value.status_code == 429
    assert EmbedderError("another failure").status_code is None


@pytest.mark.parametrize(
    "error, retried",
    [
        (urllib.error.URLError(ConnectionRefusedError(111, "refused")), True),
        (urllib.error.URLError(TimeoutError("timed out")), True),
        (urllib.error.URLError(OSError("name or service not known")), True),
        (urllib.error.URLError("unknown url type: foo"), False),
        (urllib.error.URLError(ssl.SSLCertVerificationError("expired")), False),
        (EmbedderError("wrong shape"), False),
    ],
)
def test_a_failed_connection_is_worth_a_retry(error, retried):
    assert _default_is_retryable(error) is retried


# --- embedding many sources together --------------------------------------------


def _counting_embedder(calls):
    def embed(texts):
        calls.append(len(texts))
        return np.array([[len(t), t.count("a"), 1.0] for t in texts])

    return as_embedder(embed, model_id="counting@3")


def _indexed(sources, *, calls, cache=None):
    sm = SourceManager(
        sources,
        segmenter=as_segmenter("lines"),
        embedder=_counting_embedder(calls),
        cache=cache,
    )
    report = sm.materialize()
    collection = sm._configs[sm._default_config].collection
    documents = {
        d.metadata["source_id"] + "/" + d.text: list(d.vector)
        for d in (collection[k] for k in collection)
    }
    return sm, report, documents


SOURCES = {f"s{i}": "a" * i + "\n" + "b" * i for i in range(1, 8)} | {"empty": ""}


def test_many_short_sources_cost_one_call():
    calls: list = []
    _, report, documents = _indexed(SOURCES, calls=calls)
    assert calls == [14]
    assert report["segments"] == 14
    assert documents["s3/aaa"] == [3.0, 3.0, 1.0]
    assert documents["s3/bbb"] == [3.0, 0.0, 1.0]


def test_batches_give_the_same_index_as_one_call(monkeypatch):
    whole = _indexed(SOURCES, calls=[])[2]
    for size in (1, 3, 4, 100):
        monkeypatch.setattr(sm_module, "EMBED_BATCH_SEGMENTS", size)
        calls: list = []
        assert _indexed(SOURCES, calls=calls)[2] == whole
        assert sum(calls) == 14


def test_only_what_is_not_cached_is_embedded():
    cache: dict = {}
    _indexed({"a": "one\ntwo", "b": "three"}, calls=[], cache=cache)
    calls: list = []
    more = {"a": "one\ntwo", "b": "three", "c": "four", "d": "five", "e": "four"}
    _, report, documents = _indexed(more, calls=calls, cache=cache)
    assert calls == [2]  # 'e' has the content of 'c'
    assert report["segments"] == 6
    assert {"b/three", "d/five", "e/four"} <= set(documents)


def test_batches_already_embedded_are_written_when_a_later_one_fails(monkeypatch):
    monkeypatch.setattr(sm_module, "EMBED_BATCH_SEGMENTS", 2)

    def embed(texts):
        if "bad" in texts:
            raise EmbedderError("no")
        return np.ones((len(texts), 2))

    sm = SourceManager(
        {"a": "one", "b": "two", "c": "bad", "d": "three"},
        embedder=as_embedder(embed, model_id="sometimes@2"),
    )
    with pytest.raises(EmbedderError):
        sm.materialize()
    assert len(sm._configs[sm._default_config].collection) == 2


def test_a_request_stays_within_the_limit_of_a_hosted_embedder():
    sizes: list = []

    def embed(texts):
        sizes.append(sum(map(len, texts)))
        if sizes[-1] > 120_000:
            raise EmbedderError("too many tokens in one request")
        return np.ones((len(texts), 2))

    sources = {f"d{i}": f"{i} " + "word " * 2000 for i in range(30)}
    sm = SourceManager(sources, embedder=as_embedder(embed, model_id="hosted@2"))
    sm.materialize()
    assert not sm.diagnose() and len(sizes) == 4


def test_a_source_the_embedder_refuses_costs_only_itself():
    def embed(texts):
        if "bad" in texts:
            raise EmbedderError("no")
        return np.ones((len(texts), 2))

    sources = {f"s{i}": f"good {i}" for i in range(20)} | {"last": "bad"}
    sm = SourceManager(sources, embedder=as_embedder(embed, model_id="picky@2"))
    with pytest.raises(EmbedderError):
        sm.materialize()
    assert len(sm._configs[sm._default_config].collection) == 20


class _Smallest(dict):
    """A cache that keeps its last five values."""

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        while len(self) > 5:
            del self[next(iter(self))]


def test_a_cache_that_evicts_loses_nothing():
    sources = {f"s{i}": "a" * i for i in range(1, 30)}
    expected = _indexed(sources, calls=[])[2]
    assert _indexed(sources, calls=[], cache=_Smallest())[2] == expected


def test_a_wrong_number_of_vectors_is_an_error():
    class Short(BaseEmbedder):
        model_id, dim, normalized, honored_input_types = "short@2", 2, False, ()

        def __call__(self, texts, *, input_type=None):
            return np.ones((len(list(texts)) - 1, 2))

    sm = SourceManager({"a": "one", "b": "two"}, embedder=Short())
    with pytest.raises(EmbedderError, match="0 vectors for 1 texts"):
        sm.materialize()


class _Slotted:
    __slots__ = ("size",)

    def __init__(self, size):
        self.size = size

    def __call__(self, text):
        return text.split()


class _Private:
    __slots__ = ("__size",)

    def __init__(self, size):
        self.__size = size

    def __call__(self, text):
        return text.split()


@dataclass
class _Quiet:
    """Its ``repr`` does not say what it holds."""

    size: int = field(repr=False)

    def __call__(self, text):
        return text.split()


@dataclass
class _Stops:
    words: frozenset

    def __call__(self, text):
        return [w for w in text.split() if w not in self.words]


class _Holder:
    """A callable object that holds whatever it is given."""

    def __init__(self, held):
        self.held = held

    def __call__(self, text):
        return text.split()


class _Refuses:
    """Neither its ``repr`` nor its attributes can be read."""

    def __repr__(self):
        raise NotImplementedError

    __getattr__ = __repr__


def _identity(function):
    return segmenter_identity(FunctionSegmenter(function))


@pytest.mark.parametrize(
    "one, other",
    [
        (_Slotted(3), _Slotted(9)),
        (_Holder({1: "a", "1": "b"}), _Holder({1: "c", "1": "b"})),
        (_Holder(_Every(3)), _Holder(_Every(9))),
        (_Private(3), _Private(9)),
        (_Quiet(3), _Quiet(9)),
        (_Holder(SimpleNamespace(mask="0xff")), _Holder(SimpleNamespace(mask="0x0f"))),
        (_Holder(array("i", [1])), _Holder(array("i", [2]))),
        (_Holder(re.compile("a" * 300)), _Holder(re.compile("a" * 299 + "b"))),
        (_Holder(np.array(["a", None])), _Holder(np.array(["b", None]))),
        (_Holder(_Holder(_Holder(_Every(3)))), _Holder(_Holder(_Holder(_Every(9))))),
    ],
)
def test_callable_objects_differ_by_what_they_hold(one, other):
    assert _identity(one) != _identity(other)


@pytest.mark.parametrize("held", [Lock, _Refuses, object, MagicMock, lambda: [_Refuses(), Lock(), "\udc80"]])
def test_an_object_that_says_nothing_counts_by_its_type(held):
    assert _identity(_Holder(held())) == _identity(_Holder(held()))


def test_what_a_callable_holds_is_not_written_out():
    identity = _identity(_Holder(["a password", *range(20_000)]))
    assert "password" not in identity and len(identity) < 300


def test_a_held_mapping_is_not_read_through():
    class Store(Mapping):
        def __getitem__(self, key):
            raise AssertionError("read")

        __iter__ = __len__ = __getitem__

    assert "Holder" in _identity(_Holder(Store()))


def test_use_does_not_change_an_object_with_a_repr():
    class Tokenizer(_Every):
        def __repr__(self):
            return f"Tokenizer({self.size})"

    used, new, other = Tokenizer(3), Tokenizer(3), Tokenizer(9)
    used.warned = True
    assert _identity(_Holder(used)) == _identity(_Holder(new))
    assert _identity(_Holder(used)) != _identity(_Holder(other))


def test_a_list_that_holds_another_twice_is_read_once():
    nested = []
    for _ in range(60):
        nested = [nested, nested]
    assert len(_identity(_Holder(nested))) < 300


def test_identities_are_the_same_in_the_next_process():
    code = """if True:
        from collections import ChainMap, UserDict, deque
        from functools import partial
        from types import SimpleNamespace
        import numpy as np
        from test_identity_and_batching import _Holder, _Stops, _identity
        words = frozenset("the of and to a in".split())
        held = [_Stops(words), SimpleNamespace(w=words), deque([words]), {words: words}]
        held += [UserDict(w=words), ChainMap({"w": words})]
        held += [np.array([None, words], dtype=object), object(), partial(len, words)]
        print(*map(_identity, map(_Holder, held)), _identity(_Stops(words)))
    """
    here = Path(__file__).parent
    path = os.pathsep.join(map(str, (here.parent, here)))
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": path},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in "12"
    }
    assert len(outputs) == 1


def test_callables_that_hold_each_other_have_an_identity():
    linked = [_Holder(None) for _ in range(12)]
    for one in linked:
        one.held = [other for other in linked if other is not one]
    assert len(_identity(linked[0])) < 300
