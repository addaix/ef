"""Content-hashing primitives shared across ``ef``'s layers.

Content addressing is the backbone of ``ef``'s identity and change-detection
model: a segment's id (L2, :func:`ef.segments.segment_id`), a source's content
hash (L0, :func:`ef.corpus.content_hash`) and — from the ``ArtifactGraph`` on —
every artifact id are all ``SHA-256`` over *normalized* content.

Normalizing *before* hashing is the point. Cosmetically-different encodings of
the same content — NFD vs NFC, a stray BOM, CRLF vs LF line endings, JSON with
keys in a different order — must hash *identically*, so that re-ingesting
unchanged data is a no-op rather than a spurious "change" that re-runs the
expensive downstream pipeline. This module is the **single source of truth**
for that normalization; every other ``ef`` module hashes through it.

>>> sha256_hex(normalize_text('a\\r\\nb')) == sha256_hex(normalize_text('a\\nb'))
True
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

__all__ = ["normalize_text", "canonical_json", "sha256_hex"]

#: The Unicode byte-order-mark codepoint, stripped by :func:`normalize_text`.
_BOM = "﻿"


def normalize_text(text: str) -> str:
    """Normalize ``text`` for hashing: Unicode NFC, no BOM, ``\\n`` line endings.

    The normalization makes hashing robust to differences that carry no
    meaning: a composed vs decomposed accent, a leading byte-order mark, or
    Windows vs Unix line endings. Only the *hash input* is normalized — callers
    keep the original ``text`` verbatim.

    >>> normalize_text('a\\r\\nb\\rc') == 'a\\nb\\nc'
    True
    >>> normalize_text('\\ufeffhi') == 'hi'
    True
    >>> normalize_text('café') == normalize_text('cafe\\u0301')  # NFC vs NFD
    True
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace(_BOM, "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _json_default(value: Any) -> Any:
    """``json.dumps`` fallback: sets become lists sorted by each member's canonical JSON.

    JSON calls it only for values it cannot serialise, so inputs without sets
    hash byte-identically to before. Anything else falls back to ``str``.

    >>> _json_default({3, 1, 2})
    [1, 2, 3]
    >>> _json_default(object).startswith("<class")
    True
    """
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=canonical_json)
    return str(value)


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` to deterministic JSON: sorted keys, compact separators.

    Two mappings that are equal but were built in a different key order produce
    the *same* string — so they hash identically. Non-JSON values fall back to
    their ``str`` form, so the function never raises on exotic input (at the
    cost of those values not round-tripping). Sets and frozensets become lists
    sorted by each member's canonical JSON, so they hash the same in every
    process (``str`` of a set varies with ``PYTHONHASHSEED``).

    >>> canonical_json({'b': 1, 'a': 2})
    '{"a":2,"b":1}'
    >>> canonical_json({'a': 2, 'b': 1}) == canonical_json({'b': 1, 'a': 2})
    True
    >>> canonical_json({'s': {'b', 'a'}}) == canonical_json({'s': frozenset('ab')})
    True
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def sha256_hex(payload: str | bytes) -> str:
    """Return the ``SHA-256`` hex digest of ``payload`` (``str`` is UTF-8 encoded).

    >>> sha256_hex('')
    'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
    >>> sha256_hex('abc') == sha256_hex(b'abc')
    True
    """
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _callable_identity(fn: Callable[..., Any]) -> str:
    """A best-effort stable identity string for a plain callable.

    Uses ``module.qualname`` when available. An anonymous ``lambda`` has the
    qualname ``"<lambda>"`` — distinct lambdas then collide, so a lambda
    segmenter is *not* safely content-addressable across definitions; pass a
    named function (or a :class:`~ef.segmenters.Segmenter` with an explicit
    ``segmenter_id``) when persistence/branching correctness matters. So do two
    closures, or two bound methods, that differ only in the values they hold.

    A callable without a name is known by its type and a digest of what it holds: the
    function and arguments of a ``functools.partial``, the attributes of a callable
    object. An attribute that is itself an object (a client, a lock) counts by its
    ``repr``, or by its type alone when the ``repr`` has a memory address.

    >>> from functools import partial
    >>> _callable_identity(partial(canonical_json, 3))[:18]
    'functools.partial:'
    >>> class Longer:
    ...     def __init__(self, than): self.than = than
    ...     def __call__(self, text): return len(text) > self.than
    >>> _callable_identity(Longer(3)) == _callable_identity(Longer(3))
    True
    >>> _callable_identity(Longer(3)) == _callable_identity(Longer(9))
    False
    """
    module = getattr(fn, "__module__", None) or "?"
    qualname = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None)
    if isinstance(qualname, str) and qualname:
        return f"{module}.{qualname}"
    return _value_identity(fn)


def _value_identity(value: Any) -> str:
    """A string that tells ``value`` from others, the same in every process.

    Only a plain value is shown; of anything else, the type and a digest, so what an
    object holds (it may be long, or secret) is not in the string.

    >>> _value_identity(1), _value_identity("1")
    ('1', '"1"')
    >>> _value_identity(("a", 1))[:14]
    'builtins.tuple'
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return canonical_json(value)
    return f"{_type_name(value)}:{sha256_hex(canonical_json(_described(value)))}"


def _type_name(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


#: How many callable objects deep :func:`_described` looks.
_MAX_DEPTH = 3


def _described(value: Any, *, _inside: tuple[int, ...] = (), _depth: int = 0) -> Any:
    """A JSON value that says what ``value`` holds; its type when that cannot be told."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if id(value) in _inside or _depth > _MAX_DEPTH:
        return _type_name(value)
    inner = partial(_described, _inside=(*_inside, id(value)), _depth=_depth)
    deeper = partial(inner, _depth=_depth + 1)
    try:
        if isinstance(value, Mapping):
            return {canonical_json(inner(k)): inner(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [inner(x) for x in value]
        if isinstance(value, (set, frozenset)):
            return sorted(map(inner, value), key=canonical_json)
        if isinstance(value, partial):
            held = (value.func, value.args, value.keywords)
            return ["partial", *map(deeper, held)]
        if isinstance(getattr(value, "__qualname__", None), str):
            return f"{getattr(value, '__module__', '?')}.{value.__qualname__}"
        if hasattr(value, "tobytes"):  # an array: its repr leaves out most values
            if getattr(value.dtype, "hasobject", False):  # its bytes are addresses
                return [str(value.dtype), str(value.shape), inner(value.tolist())]
            return [str(value.dtype), str(value.shape), sha256_hex(value.tobytes())]
        if not _HAS_ADDRESS.search(repr(value)):
            return [_type_name(value), repr(value)]
        if callable(value):
            return [_type_name(value), deeper(_attributes(value))]
    except Exception:  # an odd object: any of the above may be refused
        pass
    return _type_name(value)


_HAS_ADDRESS = re.compile(r"\b0x[0-9a-fA-F]+")


def _attributes(value: Any) -> dict[str, Any]:
    """What an object holds, in its ``__dict__`` and in its ``__slots__``."""
    slots: list[str] = []
    for cls in type(value).__mro__:
        names = vars(cls).get("__slots__", ())
        slots += [names] if isinstance(names, str) else names
    held = {name: getattr(value, name) for name in slots if hasattr(value, name)}
    return {**held, **getattr(value, "__dict__", {})}
