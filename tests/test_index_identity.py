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


@pytest.mark.parametrize("step", ["refresh", "rebuild"])
def test_a_stored_index_of_another_width_is_replaced_on_request(step):
    client = vd.connect("memory")
    ingest(["alpha", "beta"], embedder=_embedder(16), store=client)
    sm = SourceManager(["alpha", "beta"], embedder=_embedder(8), store=client)
    with pytest.raises(Exception, match="[Dd]imension"):
        sm.materialize()  # opened by mistake with another embedder: nothing is lost
    assert len(client.get_collection("ef_default")) == 2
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


def test_a_name_that_moves_away_leaves_the_index_of_the_other_name():
    sm = SourceManager(["alpha", "beta"])
    sm.register_config("a", embedder=_embedder(16))
    sm.materialize()
    sm.register_config("b", embedder=_embedder(16))  # the same pipeline
    assert sm.search("beta", config="b", limit=1)[0].segment["text"] == "beta"
    sm.register_config("a", embedder=_embedder(8))
    sm.materialize("a")
    for name in ("a", "b"):
        assert sm.search("beta", config=name, limit=1)[0].segment["text"] == "beta"
        assert not sm.diagnose(name)


def test_a_name_that_joins_an_indexed_pipeline_shares_its_index():
    sm = SourceManager(["alpha", "beta"])
    sm.register_config("a", embedder=_embedder(16))
    sm.register_config("b", embedder=_embedder(8))
    sm.materialize()
    sm.register_config("a", embedder=_embedder(8))
    for name in ("a", "b"):
        assert not sm.diagnose(name)


def test_a_recreated_collection_keeps_its_name_and_metric():
    client = vd.connect("memory")
    client.create_collection(_collection_name("default"), metric="dot")
    sm = SourceManager(["alpha"], embedder=_embedder(16), store=client)
    sm.materialize()
    sm.register_config("default", embedder=_embedder(8))
    sm.materialize()
    assert list(client.list_collections()) == ["ef_default"]
    assert client.get_collection("ef_default").metric == "dot"
