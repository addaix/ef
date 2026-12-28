"""Every piece of every source stays in the index, and a replaced config leaves it."""

import numpy as np
import pytest
import vd

from ef import SourceManager, as_embedder, hierarchical, ingest
from ef.source_manager import _collection_name

FOOTER = "All rights reserved."


def _counts(texts, *, width):
    out = np.zeros((len(texts), width), dtype=float)
    for row, text in enumerate(texts):
        for char in text.lower():
            out[row, ord(char) % width] += 1.0
    return out


def _embedder(width=16, name="counts"):
    return as_embedder(
        lambda texts: _counts(list(texts), width=width), model_id=f"{name}@{width}"
    )


def _texts(collection, source_id=None):
    docs = [collection[key] for key in collection]
    return sorted(
        d.text
        for d in docs
        if source_id is None or d.metadata["source_id"] == source_id
    )


def _former_layout(collection):
    """Rewrite ``collection`` as earlier versions did: one document per distinct text."""
    docs = [collection[key] for key in list(collection)]
    for key in list(collection):
        del collection[key]
    for doc in docs:
        metadata = dict(doc.metadata)
        key = metadata.pop("ef_segment_id", doc.id)
        collection[key] = vd.Document(
            id=key, text=doc.text, vector=doc.vector, metadata=metadata
        )


# -- pieces that sources share ----------------------------------------------


def _two_sources(**kwargs):
    corpus = {"a": f"alpha\n{FOOTER}", "b": f"beta\n{FOOTER}"}
    return SourceManager(corpus, segmenter="lines", embedder=_embedder(), **kwargs)


def test_two_sources_keep_the_piece_they_share():
    sm = _two_sources()
    assert sm.materialize()["segments"] == 4
    collection = sm.searchable().collection
    assert _texts(collection, "a") == [FOOTER, "alpha"]
    assert _texts(collection, "b") == [FOOTER, "beta"]
    hits = [h for h in sm.search(FOOTER) if h.segment["text"] == FOOTER]
    assert {h.source_id for h in hits} == {"a", "b"}
    assert len({h.segment["id"] for h in hits}) == 2


@pytest.mark.parametrize("auto_refresh", [False, True])
def test_removing_a_source_leaves_the_shared_piece_of_the_other(auto_refresh):
    sm = _two_sources(auto_refresh=auto_refresh)
    sm.materialize()
    del sm.corpus["b"]
    sm.refresh()
    assert _texts(sm.searchable().collection) == [FOOTER, "alpha"]
    assert not sm.diagnose()


def test_a_piece_repeated_in_one_source_is_kept_at_each_place():
    sm = SourceManager({"a": "yes\nno\nyes"}, segmenter="lines", embedder=_embedder())
    sm.materialize()
    hits = [h.segment for h in sm.search("yes") if h.segment["text"] == "yes"]
    assert sorted(seg["start"] for seg in hits) == [0, 7]


def test_materializing_again_writes_the_same_documents():
    sm = _two_sources()
    sm.materialize()
    before = set(sm.searchable().collection)
    sm.materialize()
    assert set(sm.searchable().collection) == before


def test_a_piece_keeps_its_document_when_others_move():
    sm = SourceManager({"a": "one\ntwo"}, segmenter="lines", embedder=_embedder())
    sm.materialize()
    sm.corpus["a"] = "zero\none\ntwo"
    sm.materialize()
    assert _texts(sm.searchable().collection) == ["one", "two", "zero"]


def test_a_parent_pointer_leads_to_the_parent_in_the_index():
    segmenter = hierarchical(["lines", lambda text: text.split()])
    sm = SourceManager(
        {"a": "one two\nthree", "b": "one two"},
        segmenter=segmenter,
        embedder=_embedder(),
    )
    sm.materialize()
    collection = sm.searchable().collection
    words = [h for h in sm.search("one", limit=20) if h.segment["text"] == "one"]
    assert len(words) == 2
    for hit in words:
        parent = collection[hit.segment["parent_id"]]
        assert parent.text == "one two"
        assert parent.metadata["source_id"] == hit.source_id


def test_an_id_chosen_by_the_segmenter_is_kept_in_the_metadata():
    def numbered(text):
        for n, line in enumerate(text.split("\n")):
            yield {"text": line, "id": f"line-{n}"}

    sm = _two_sources()
    sm.register_config("numbered", segmenter=numbered, embedder=_embedder())
    sm.materialize()
    hits = sm.search(FOOTER, config="numbered", limit=2)
    assert [h.segment["metadata"]["segment_id"] for h in hits] == ["line-1", "line-1"]
    assert "segment_id" not in sm.search(FOOTER)[0].segment.get("metadata", {})


def test_a_segment_id_in_the_metadata_of_the_caller_stays():
    def mine(text):
        yield {"text": text, "id": "whole", "metadata": {"segment_id": "mine"}}

    idx = ingest(["alpha"], segmenter=mine, embedder=_embedder())
    assert idx.search("alpha")[0].segment["metadata"]["segment_id"] == "mine"


# -- an index written by an earlier version ----------------------------------


def _former_index():
    client = vd.connect("memory")
    _two_sources(store=client).materialize()
    _former_layout(client.get_collection("ef_default"))
    return client


def test_an_index_of_an_earlier_version_opens_and_answers():
    sm = _two_sources(store=_former_index())
    assert sm.search("beta", limit=1)[0].segment["text"] == "beta"
    assert sm.search("beta", limit=1)[0].source_id == "b"


def test_refresh_brings_an_index_of_an_earlier_version_up_to_date():
    sm = _two_sources(store=_former_index())
    assert sm.diagnose().misconfigured == ("a", "b")
    sm.refresh()
    assert _texts(sm.searchable().collection) == [FOOTER, FOOTER, "alpha", "beta"]
    assert not sm.diagnose()


def test_materialize_replaces_the_documents_of_an_earlier_version():
    sm = _two_sources(store=_former_index())
    sm.materialize()
    assert _texts(sm.searchable().collection) == [FOOTER, FOOTER, "alpha", "beta"]
    assert not sm.diagnose()


def test_materializing_one_source_leaves_the_former_documents_of_another():
    sm = _two_sources(store=_former_index())  # the one footer left is the one of "b"
    sm.materialize(sources=["a"])
    collection = sm.searchable().collection
    assert _texts(collection, "a") == [FOOTER, "alpha"]
    assert _texts(collection, "b") == [FOOTER, "beta"]


# -- registering another pipeline under a name -------------------------------


def test_a_replaced_config_is_forgotten():
    sm = SourceManager({"a": "one two\nthree"}, segmenter="lines", embedder=_embedder())
    old = sm.configs["default"]
    sm.materialize()
    new = sm.register_config("default", segmenter="recursive", embedder=_embedder())
    assert sm.materialize()["configs"] == 1
    assert _texts(sm.searchable().collection) == ["one two\nthree"]
    assert sm.configs == {"default": new}
    with pytest.raises(KeyError):
        sm.search("one", config=old)


@pytest.mark.parametrize("step", ["materialize", "refresh", "rebuild"])
def test_a_config_can_be_replaced_by_one_of_another_width(step):
    sm = SourceManager(["alpha", "beta"], embedder=_embedder(16))
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    getattr(sm, step)()
    assert sm.search("beta", limit=1)[0].segment["text"] == "beta"
    assert not sm.diagnose()


@pytest.mark.parametrize("former_layout", [False, True])
@pytest.mark.parametrize("step", ["refresh", "rebuild"])
def test_a_stored_index_of_another_width_is_replaced_on_request(step, former_layout):
    client = vd.connect("memory")
    ingest(["alpha", "beta"], embedder=_embedder(16), store=client)
    collection = client.get_collection("ef_default")
    if former_layout:
        _former_layout(collection)
    before = {key: collection[key] for key in collection}
    sm = SourceManager(["alpha", "beta"], embedder=_embedder(8), store=client)
    with pytest.raises(ValueError, match="dimension"):
        sm.materialize()  # opened by mistake with another embedder: nothing is lost
    assert {key: collection[key] for key in collection} == before
    getattr(sm, step)()
    assert sm.search("beta", limit=1)[0].segment["text"] == "beta"
    assert not sm.diagnose()


def test_the_replaced_index_stays_when_the_new_embedder_fails():
    def fails(texts):
        raise RuntimeError("no service")

    sm = SourceManager(["alpha", "beta"], embedder=_embedder())
    sm.materialize()
    sm.register_config("default", embedder=as_embedder(fails, model_id="fails@16"))
    with pytest.raises(RuntimeError):
        sm.materialize()
    assert _texts(sm.searchable().collection) == ["alpha", "beta"]


def test_going_back_to_the_indexed_pipeline_keeps_its_documents():
    calls = []

    def counting(texts):
        calls.append(len(texts))
        return _counts(list(texts), width=16)

    first = as_embedder(counting, model_id="counting@16")
    sm = SourceManager(["alpha", "beta"], embedder=first)
    sm.materialize()
    n_calls = len(calls)
    sm.register_config("default", embedder=_embedder(8))
    sm.register_config("default", embedder=first)
    assert not sm.diagnose()
    assert len(calls) == n_calls


def test_refreshing_after_a_replacement_is_not_undone_by_a_partial_materialize():
    sm = SourceManager({"a": "alpha", "b": "beta"}, embedder=_embedder())
    sm.materialize()
    sm.register_config("default", segmenter="lines", embedder=_embedder())
    sm.refresh()
    sm.materialize(sources=["a"])
    assert not sm.diagnose()


def test_two_names_of_one_pipeline_then_one_moves_away():
    for moving, staying in (("a", "b"), ("b", "a")):
        sm = SourceManager(["alpha", "beta"])
        for name in ("a", "b"):
            sm.register_config(name, embedder=_embedder(16))
        sm.materialize()
        sm.register_config(moving, embedder=_embedder(8))
        assert sm.materialize()["configs"] == 2
        for name in (moving, staying):
            assert sm.search("beta", config=name, limit=1)[0].segment["text"] == "beta"
            assert not sm.diagnose(name)


def test_a_stored_index_is_found_again_under_its_own_name():
    client = vd.connect("memory")
    sm = SourceManager(["alpha", "beta"], store=client)
    sm.register_config("x", embedder=_embedder(16))
    sm.materialize()
    sm.register_config("y", embedder=_embedder(16))
    sm.materialize()
    again = SourceManager(["alpha", "beta"], store=client)
    again.register_config("y", embedder=_embedder(16))
    assert not again.diagnose("y")


def test_only_the_documents_of_the_replaced_config_are_deleted():
    client = vd.connect("memory")
    right, wrong = _embedder(16, name="right"), _embedder(16, name="wrong")
    corpus = {"a": "alpha", "b": "beta"}
    SourceManager(corpus, embedder=right, store=client).materialize()
    sm = SourceManager({**corpus, "c": "gamma"}, embedder=wrong, store=client)
    sm.register_config("default", embedder=right)  # the mistake is put right
    sm.materialize(sources=["c"])
    assert not sm.diagnose()
    assert _texts(sm.searchable().collection) == ["alpha", "beta", "gamma"]


def test_materialize_leaves_the_documents_of_a_config_it_never_had():
    client = vd.connect("memory")
    first, second = _embedder(16, name="first"), _embedder(16, name="second")
    SourceManager({"a": "alpha"}, embedder=first, store=client).materialize()
    sm = SourceManager({"b": "beta"}, embedder=second, store=client)
    sm.materialize()
    assert _texts(sm.searchable().collection) == ["alpha", "beta"]


def test_refresh_without_deletion_keeps_the_replaced_documents():
    sm = SourceManager({"a": "one two\nthree"}, segmenter="lines", embedder=_embedder())
    sm.materialize()
    sm.register_config("default", segmenter="recursive", embedder=_embedder())
    sm.refresh(mode="none")
    assert _texts(sm.searchable().collection) == ["one two", "one two\nthree", "three"]
    sm.materialize()
    assert _texts(sm.searchable().collection) == ["one two\nthree"]


def test_auto_refresh_goes_on_after_going_back_to_a_pipeline():
    first = _embedder(16)
    sm = SourceManager({"a": "alpha"}, embedder=first, auto_refresh=True)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    sm.register_config("default", embedder=first)
    sm.corpus["b"] = "beta"
    assert not sm.diagnose()


@pytest.mark.parametrize("step", ["materialize", "refresh", "rebuild"])
def test_an_emptied_index_takes_vectors_of_another_width(step):
    client = vd.connect("memory")
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(16), store=client)
    sm.materialize()
    del sm.corpus["a"]
    sm.refresh()
    again = SourceManager({"b": "beta"}, embedder=_embedder(8), store=client)
    getattr(again, step)()
    assert not again.diagnose()


def test_a_recreated_collection_keeps_its_name_and_metric():
    client = vd.connect("memory")
    client.create_collection(_collection_name("default"), metric="dot")
    sm = SourceManager(["alpha"], embedder=_embedder(16), store=client)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    sm.materialize()
    assert list(client.list_collections()) == ["ef_default"]
    assert client.get_collection("ef_default").metric == "dot"


@pytest.mark.parametrize("width", [16, 8])
@pytest.mark.parametrize("moving", ["x", "y"])
def test_a_replaced_config_is_forgotten_also_when_another_name_joins(width, moving):
    second = _embedder(width, name="second")
    sm = _two_sources()
    sm.register_config("x", segmenter="lines", embedder=_embedder(16))
    sm.materialize("x")
    for name in ("x", "y"):
        sm.register_config(name, embedder=second)
    sm.register_config(moving, embedder=second if moving == "x" else _embedder(4))
    sm.materialize("x")
    assert not sm.diagnose("x")
    assert len(sm.searchable("x").collection) == 2


def test_a_width_that_is_refused_deletes_nothing():
    client = vd.connect("memory")
    SourceManager({"z": "zeta"}, embedder=_embedder(16, "other"), store=client).materialize()
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(16), store=client)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    with pytest.raises(ValueError, match="dimension"):
        sm.materialize()
    assert _texts(sm.searchable().collection) == ["alpha", "zeta"]
    sm.refresh()
    assert not sm.diagnose()


def test_a_failure_in_a_later_batch_loses_nothing(monkeypatch):
    monkeypatch.setattr("ef.source_manager.EMBED_BATCH_SEGMENTS", 1)
    corpus = {str(i): f"text {i}" for i in range(4)}
    sm = SourceManager(corpus, embedder=_embedder())
    sm.materialize()
    calls = []

    def fails_after_one(texts):
        calls.append(texts)
        if len(calls) == 2:
            raise RuntimeError("no service")
        return _counts(list(texts), width=16)

    sm.register_config("default", embedder=as_embedder(fails_after_one, model_id="f@16"))
    with pytest.raises(RuntimeError, match="no service"):
        sm.materialize()
    assert _texts(sm.searchable().collection) == sorted(corpus.values())
    sm.materialize()
    assert not sm.diagnose()


def _failing_write(monkeypatch, *, at):
    write, calls = SourceManager._write_document, []

    def failing(*args):
        calls.append(args)
        if len(calls) >= at:
            raise RuntimeError("not about the width")
        write(*args)

    monkeypatch.setattr(SourceManager, "_write_document", staticmethod(failing))


@pytest.mark.parametrize("at", [1, 2])
def test_a_collection_is_not_created_again_for_any_other_error(monkeypatch, at):
    client = vd.connect("memory")
    collection = client.create_collection("ef_default")
    sm = SourceManager(["alpha", "beta"], embedder=_embedder(), store=client)
    _failing_write(monkeypatch, at=at)
    with pytest.raises(RuntimeError, match="not about the width"):
        sm.materialize()
    assert sm.searchable().collection is collection
    assert len(collection) == at - 1


def test_a_collection_of_the_caller_is_never_created_again():
    collection = vd.connect("memory").create_collection("mine")
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(16), store=collection)
    sm.materialize()
    del sm.corpus["a"]
    sm.refresh()
    again = SourceManager({"b": "beta"}, embedder=_embedder(8), store=collection)
    with pytest.raises(ValueError, match="dimension"):
        again.materialize()


def test_back_to_a_pipeline_keeps_its_documents():
    first, corpus = _embedder(name="first"), {"a": "alpha", "b": "beta"}
    sm = SourceManager(corpus, embedder=first)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(name="second"))
    sm.register_config("default", embedder=first)
    sm.materialize(sources=["a"])
    assert not sm.diagnose()


def test_every_config_that_had_the_name_is_replaced():
    sm = SourceManager({"a": "one\ntwo"}, segmenter="lines", embedder=_embedder())
    sm.materialize()
    for name in ("second", "third"):
        sm.register_config("default", embedder=_embedder(name=name))
    sm.materialize()
    assert _texts(sm.searchable().collection) == ["one\ntwo"]


def test_a_search_result_does_not_show_the_key_of_the_index():
    idx = ingest(["alpha"], embedder=_embedder())
    assert "ef_segment_id" not in (idx.search("alpha")[0].segment.get("metadata") or {})


@pytest.mark.parametrize("bad", [float("nan"), None])
def test_vectors_that_are_refused_for_their_values_delete_nothing(monkeypatch, bad):
    sm = SourceManager(["alpha", "beta"], embedder=_embedder())
    sm.materialize()
    collection = sm.searchable().collection
    write = type(collection).__setitem__

    def finite_only(self, key, document):
        if not len(document.vector) or not np.isfinite(document.vector).all():
            raise RuntimeError("not a vector")
        write(self, key, document)

    monkeypatch.setattr(type(collection), "__setitem__", finite_only)
    width = 0 if bad is None else 16
    broken = as_embedder(lambda ts: np.full((len(ts), width), bad or 0.0), model_id="b@16")
    sm.register_config("default", embedder=broken)
    with pytest.raises(RuntimeError, match="not a vector"):
        sm.materialize()
    assert sm.searchable().collection is collection
    assert _texts(collection) == ["alpha", "beta"]


def test_documents_of_another_origin_stay_when_a_config_is_replaced():
    client = vd.connect("memory")
    SourceManager({"z": "zeta"}, embedder=_embedder(name="other"), store=client).materialize()
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(name="first"), store=client)
    sm.materialize()
    sm.register_config("default", segmenter="lines", embedder=_embedder(name="second"))
    sm.materialize()
    assert _texts(sm.searchable().collection) == ["alpha", "zeta"]


def test_nothing_written_deletes_nothing():
    sm = SourceManager(["alpha", "beta"], embedder=_embedder(name="first"))
    sm.materialize()
    sm.register_config("default", embedder=_embedder(name="second"))
    sm.materialize(sources=[])
    assert _texts(sm.searchable().collection) == ["alpha", "beta"]


# -- a write that fails half way ----------------------------------------------


def _failing_at(monkeypatch, nth):
    """Make the ``nth`` document of the next materialize fail, once."""
    write, calls = SourceManager._write_document, iter(range(1, 1000))

    def failing(*args):
        if next(calls) == nth:
            raise OSError("the store went away")
        write(*args)

    monkeypatch.setattr(SourceManager, "_write_document", staticmethod(failing))


@pytest.mark.parametrize("mode", ["none", "incremental", "full"])
def test_a_source_written_in_part_is_reported_and_completed(monkeypatch, mode):
    corpus = {"a": "one\ntwo", "b": "three\nfour\nfive"}
    sm = SourceManager(corpus, segmenter="lines", embedder=_embedder())
    _failing_at(monkeypatch, 4)
    with pytest.raises(OSError):
        sm.materialize()
    assert _texts(sm.searchable().collection, "b") == ["three"]
    report = sm.diagnose()
    assert (report.stale, report.missing, report.fresh) == (("b",), (), ("a",))
    assert sm.refresh(mode=mode).modified == ("b",)
    assert _texts(sm.searchable().collection, "b") == ["five", "four", "three"]
    assert not sm.diagnose()


def test_a_document_that_is_gone_is_reported():
    sm = _two_sources()
    sm.materialize()
    collection = sm.searchable().collection
    del collection[next(k for k in collection if collection[k].text == "alpha")]
    assert sm.diagnose().stale == ("a",)


def test_an_index_that_does_not_record_the_number_of_segments_is_not_stale():
    """Such an index, of an earlier version, would else be embedded again for nothing."""
    sm = _two_sources()
    sm.materialize()
    collection = sm.searchable().collection
    for key in list(collection):
        doc = collection[key]
        metadata = {k: v for k, v in doc.metadata.items() if k != "ef_segment_count"}
        collection[key] = vd.Document(
            id=key, text=doc.text, vector=doc.vector, metadata=metadata
        )
    assert not sm.diagnose()


def test_a_search_result_does_not_show_the_number_of_segments():
    sm = _two_sources()
    sm.materialize()
    segment = sm.search("alpha", limit=1)[0].segment
    assert "ef_segment_count" not in segment["metadata"]


# -- a collection that could not be created again ------------------------------


@pytest.mark.parametrize("step", ["materialize", "refresh", "rebuild"])
@pytest.mark.parametrize("fails", ["delete_collection", "create_collection"])
def test_a_collection_that_was_lost_is_created_at_the_next_try(monkeypatch, step, fails):
    client = vd.connect("memory")
    corpus = {"a": f"alpha\n{FOOTER}"}
    sm = SourceManager(corpus, segmenter="lines", embedder=_embedder(16), store=client)
    sm.materialize()
    sm.register_config("default", segmenter="lines", embedder=_embedder(8))
    real = getattr(client, fails)

    def fail(name, **kwargs):
        if fails == "delete_collection":
            real(name)  # it is gone, and the answer is lost
        raise OSError("the store went away")

    monkeypatch.setattr(client, fails, fail)
    with pytest.raises(OSError):
        sm.materialize()
    monkeypatch.undo()
    getattr(sm, step)()
    assert _texts(sm.searchable().collection) == [FOOTER, "alpha"]
    assert not sm.diagnose() and sm.search("alpha", limit=1)[0].segment["text"] == "alpha"


def test_a_lost_collection_keeps_its_metric(monkeypatch):
    client = vd.connect("memory")
    client.create_collection(_collection_name("default"), metric="dot")
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(16), store=client)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    create = client.create_collection
    monkeypatch.setattr(client, "create_collection", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        sm.materialize()
    with pytest.raises(ZeroDivisionError):  # and says so for as long as it lasts
        sm.search("alpha")
    monkeypatch.setattr(client, "create_collection", create)
    sm.materialize()
    assert sm.searchable().collection.metric == "dot"


# -- auto-refresh, there and back ----------------------------------------------


@pytest.mark.parametrize("other_name", [False, True])
@pytest.mark.parametrize("width", [8, 16])
def test_an_edit_before_materialize_leaves_the_index_of_the_other_config(
    width, other_name
):
    first, second = _embedder(16), _embedder(width, name="second")
    sm = SourceManager({"a": "alpha", "b": "beta"}, embedder=first, auto_refresh=True)
    sm.materialize()
    if other_name:
        sm.register_config("other", embedder=first)
    sm.register_config("default", embedder=second)
    sm.materialize()
    sm.register_config("default", embedder=first)
    sm.corpus["a"] = "alpha, edited"  # nothing of this config is indexed yet
    assert _texts(sm.searchable("default").collection) == ["alpha", "beta"]
    sm.materialize()
    assert _texts(sm.searchable("default").collection) == ["alpha, edited", "beta"]
    sm.corpus["b"] = "beta, edited"  # and now it is kept up to date again
    assert _texts(sm.searchable("default").collection) == [
        "alpha, edited",
        "beta, edited",
    ]


def _there_and_back(width, corpus=None):
    """An index of the second config, under a name that has the first one again."""
    first, second = _embedder(16), _embedder(width, name="second")
    corpus = corpus or {"a": "alpha", "b": "beta"}
    sm = SourceManager(corpus, embedder=first, auto_refresh=True)
    sm.materialize()
    sm.register_config("default", embedder=second)
    sm.materialize()
    sm.register_config("default", embedder=first)
    return sm


@pytest.mark.parametrize("width", [8, 16])
def test_a_deletion_before_materialize_is_applied_at_once(width):
    sm = _there_and_back(width)
    del sm.corpus["a"]
    assert _texts(sm.searchable().collection) == ["beta"]


@pytest.mark.parametrize("sources", [[], ["not there"]])
def test_a_materialize_that_writes_nothing_leaves_the_index_waiting(sources):
    sm = _there_and_back(8)
    sm.materialize(sources=sources)
    sm.corpus["a"] = "alpha, edited"
    assert _texts(sm.searchable().collection) == ["alpha", "beta"]


def test_a_config_that_moves_to_another_name_s_index_waits_too():
    a, b, c = _embedder(16), _embedder(16, name="b"), _embedder(8, name="c")
    sm = SourceManager({"a": "alpha", "b": "beta"}, embedder=c, auto_refresh=True)
    sm.materialize()
    sm.register_config("default", embedder=a)
    sm.register_config("other", embedder=a)
    sm.materialize()
    sm.register_config("other", embedder=b)  # `a` goes back to the index of `default`
    sm.corpus["a"] = "alpha, edited"
    assert _texts(sm.searchable("default").collection) == ["alpha", "beta"]
    sm.materialize()
    assert _texts(sm.searchable("default").collection) == ["alpha, edited", "beta"]


def test_an_emptied_index_goes_on_being_refreshed():
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(), auto_refresh=True)
    sm.materialize()
    del sm.corpus["a"]
    sm.corpus["b"] = "beta"
    assert _texts(sm.searchable().collection) == ["beta"]


def test_one_document_of_the_config_among_others_is_enough_to_go_on():
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(), auto_refresh=True)
    collection = sm.searchable().collection
    foreign = {"source_id": "x", "config_hash": "another"}
    collection["0"] = vd.Document(
        id="0", text="foreign", vector=[1.0] * 16, metadata=foreign
    )
    sm.materialize()
    sm.corpus["b"] = "beta"
    assert _texts(collection) == ["alpha", "beta", "foreign"]


def test_a_missing_copy_of_a_repeated_piece_is_reported():
    sm = SourceManager({"a": "yes\nno\nyes"}, segmenter="lines", embedder=_embedder())
    sm.materialize()
    collection = sm.searchable().collection
    del collection[next(k for k in collection if collection[k].text == "yes")]
    assert sm.diagnose().stale == ("a",)


@pytest.mark.parametrize("width", [8, 16])
def test_registering_again_after_a_loss_keeps_the_metric(monkeypatch, width):
    client = vd.connect("memory")
    client.create_collection(_collection_name("default"), metric="dot")
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(16), store=client)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    with monkeypatch.context() as m:
        m.setattr(client, "create_collection", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            sm.materialize()
    sm.register_config("default", embedder=_embedder(width))
    sm.materialize()
    assert sm.searchable().collection.metric == "dot"
    assert _texts(sm.searchable().collection) == ["alpha"]


@pytest.mark.parametrize("fails", ["delete_collection", "create_collection"])
def test_a_collection_that_is_there_after_the_failure_is_used(monkeypatch, fails):
    """The deletion failed and changed nothing, or the creation worked and its answer was lost."""
    client = vd.connect("memory")
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(16), store=client)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    create = client.create_collection

    def fail(name, **kwargs):
        if fails == "create_collection":
            create(name, **kwargs)
        raise OSError("the store went away")

    with monkeypatch.context() as m:
        m.setattr(client, fails, fail)
        with pytest.raises(OSError):
            sm.materialize()
    sm.materialize()
    assert _texts(sm.searchable().collection) == ["alpha"] and not sm.diagnose()


@pytest.mark.parametrize(
    "call",
    ["diagnose", "refresh", "rebuild", "gc_orphans", "searchable", "search", "edit"],
)
def test_every_call_after_a_loss_uses_a_collection_that_exists(monkeypatch, call):
    client = vd.connect("memory")
    sm = SourceManager(
        {"a": "alpha"}, embedder=_embedder(16), store=client, auto_refresh=True
    )
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    sm._materialized.add(sm.configs["default"])  # as after an earlier materialize
    with monkeypatch.context() as m:
        m.setattr(client, "create_collection", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            sm.materialize()
    assert _collection_name("default") not in client
    if call == "edit":
        sm.corpus["b"] = "beta"
    else:
        getattr(sm, call)(*(["alpha"] if call == "search" else []))
    assert _collection_name("default") in client
    kept = client.get_collection(_collection_name("default"))
    assert _texts(kept) == _texts(sm.searchable().collection)


def test_a_source_added_before_materialize_waits_and_is_then_there():
    sm = _there_and_back(8)
    sm.corpus["c"] = "gamma"
    assert _texts(sm.searchable().collection) == ["alpha", "beta"]
    assert sm.diagnose().missing == ("c",)
    sm.materialize()
    assert _texts(sm.searchable().collection) == ["alpha", "beta", "gamma"]


def test_a_config_that_waits_does_not_hold_up_the_others():
    """Several wait and several do not, so in any order one that waits comes before a live one."""
    waiting, live = [f"w{i}" for i in range(4)], [f"live{i}" for i in range(4)]
    first = {name: _embedder(16, name=name) for name in waiting}
    sm = SourceManager({"a": "alpha"}, auto_refresh=True)
    for name in live:
        sm.register_config(name, embedder=_embedder(4, name=name))
    for name in waiting:
        sm.register_config(name, embedder=first[name])
    sm.materialize()
    for name in waiting:
        sm.register_config(name, embedder=_embedder(8, name=name + " second"))
        sm.materialize(name)
        sm.register_config(name, embedder=first[name])
    sm.corpus["b"] = "beta"
    for name in live:
        assert _texts(sm.searchable(name).collection) == ["alpha", "beta"]
    for name in waiting:
        assert _texts(sm.searchable(name).collection) == ["alpha"]


@pytest.mark.parametrize(
    "metadata", [{}, {"source_id": "x", "config_hash": "never registered here"}]
)
def test_documents_that_nothing_will_replace_do_not_stop_auto_refresh(metadata):
    client = vd.connect("memory")
    collection = client.create_collection(_collection_name("default"))
    collection["0"] = vd.Document(
        id="0", text="foreign", vector=[1.0] * 16, metadata=metadata
    )
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(), store=client, auto_refresh=True)
    sm.materialize()
    del sm.corpus["a"]
    sm.corpus["b"] = "beta"
    collection = sm.searchable().collection
    assert sorted(collection[k].text for k in collection) == ["beta", "foreign"]


def test_a_registration_that_the_store_fails_can_be_done_again(monkeypatch):
    client = vd.connect("memory")
    shared = _embedder(16)
    sm = SourceManager({"a": "alpha"}, embedder=shared, store=client)
    sm.register_config("other", embedder=shared)
    sm.materialize()
    get = client.get_collection

    def fail(name):
        if name == _collection_name("default"):
            raise OSError("the store went away")
        return get(name)

    before = sm.configs
    with monkeypatch.context() as m:
        m.setattr(client, "get_collection", fail)
        with pytest.raises(OSError):
            sm.register_config("other", embedder=_embedder(16, name="b"))
    assert sm.configs == before
    assert sm.search("alpha", config="other")[0].segment["text"] == "alpha"
    sm.register_config("other", embedder=_embedder(16, name="b"))
    sm.materialize()
    assert [_texts(sm.searchable(n).collection) for n in before] == [["alpha"], ["alpha"]]


def test_a_store_that_does_not_answer_is_not_taken_for_a_lost_collection(monkeypatch):
    client = vd.connect("memory")
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(16), store=client)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    with monkeypatch.context() as m:
        m.setattr(client, "create_collection", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            sm.materialize()
    created = []
    with monkeypatch.context() as m:
        m.setattr(client, "get_collection", lambda name: 1 / 0)
        m.setattr(client, "create_collection", lambda *a, **k: created.append(a))
        with pytest.raises(ZeroDivisionError):
            sm.materialize()
    assert created == []


@pytest.mark.parametrize("width", [8, 16])
def test_a_source_after_materialize_of_an_empty_corpus_replaces_the_index(width):
    sm = SourceManager({"a": "alpha"}, embedder=_embedder(16), auto_refresh=True)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(width, name="second"))
    del sm.corpus["a"]
    sm.materialize()
    assert _texts(sm.searchable().collection) == ["alpha"]  # nothing written: it stays
    sm.materialize(sources=[])
    sm.corpus["b"] = "beta"
    assert _texts(sm.searchable().collection) == ["beta"]
    sm.corpus["c"] = "gamma"
    assert _texts(sm.searchable().collection) == ["beta", "gamma"]


@pytest.mark.parametrize("width", [8, 16])
def test_a_text_after_materialize_of_an_emptied_source_is_indexed(width):
    sm = SourceManager(
        {"a": "alpha"}, segmenter="lines", embedder=_embedder(16), auto_refresh=True
    )
    sm.materialize()
    sm.register_config(
        "default", segmenter="lines", embedder=_embedder(width, name="second")
    )
    sm.corpus["a"] = ""
    sm.materialize()
    sm.corpus["a"] = "alpha again"
    assert _texts(sm.searchable().collection) == ["alpha again"]


@pytest.mark.parametrize("width", [8, 16])
def test_an_index_that_deletions_emptied_does_not_wait(width):
    sm = _there_and_back(width)
    del sm.corpus["a"], sm.corpus["b"]
    sm.corpus["c"] = "gamma"
    assert _texts(sm.searchable().collection) == ["gamma"]


def test_an_index_with_one_source_of_the_config_does_not_wait():
    sm = _there_and_back(16)
    sm.refresh(sources=["a"], mode="scoped_full")
    sm.corpus["a"] = "alpha, edited"
    assert _texts(sm.searchable().collection) == ["alpha, edited", "beta"]


def test_a_config_under_any_name_waits():
    first, second = _embedder(16), _embedder(8, name="second")
    sm = SourceManager({"a": "alpha"}, auto_refresh=True)
    for embedder in (first, second):
        sm.register_config("other", embedder=embedder)
        sm.materialize()
    sm.register_config("other", embedder=first)
    sm.corpus["a"] = "alpha, edited"
    assert _texts(sm.searchable("other").collection) == ["alpha"]


def test_a_registration_that_failed_changes_nothing(monkeypatch):
    client = vd.connect("memory")
    shared = _embedder(16)
    sm = SourceManager({"a": "alpha"}, embedder=shared, store=client)
    sm.register_config("other", embedder=shared)
    sm.materialize()
    with monkeypatch.context() as m:
        m.setattr(client, "get_collection", lambda name: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            sm.register_config("other", embedder=_embedder(16, name="b"))
    sm.materialize()
    assert _texts(sm.searchable("other").collection) == ["alpha"]
