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
from collections import ChainMap, UserDict, deque
from collections.abc import Callable
from dataclasses import is_dataclass
from functools import partial
from types import MappingProxyType, SimpleNamespace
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
    function and arguments of a ``functools.partial``, the fields of a dataclass, and what
    these hold in turn. Another object counts by its ``repr``. When that has a memory
    address, as the default one does, a callable object counts by its attributes and any
    other (a client, a lock) by its type alone.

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
    """A string that tells ``value`` from others, the same in the next process.

    Only a plain value is shown; of anything else, the type and a digest, so what an
    object holds (it may be long, or secret) is not in the string.

    >>> _value_identity(1), _value_identity("1")
    ('1', '"1"')
    >>> _value_identity(("a", 1))[:14]
    'builtins.tuple'
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return canonical_json(value)
    return f"{_type_name(value)}:{_digest(value, {})}"


def _type_name(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _digest(value: Any, seen: dict[int, tuple[Any, str]]) -> str:
    """The digest of what ``value`` holds; of its type when that cannot be read.

    ``seen`` has the digests by ``id``, with the values so that no ``id`` is used again:
    each object is read once, and one that holds itself is known there by its type.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        try:
            return canonical_json(value)
        except ValueError:  # an integer too long to write
            return hex(value)
    if id(value) not in seen:
        name = _type_name(value)
        seen[id(value)] = value, name
        try:
            held = canonical_json([name, _held(value, lambda x: _digest(x, seen))])
        except Exception:  # an odd object may refuse any question
            held = name
        seen[id(value)] = value, sha256_hex(held.encode("utf-8", "surrogatepass"))
    return seen[id(value)][1]


def _held(value: Any, digest: Callable[[Any], str]) -> Any:
    """What ``value`` holds, as JSON, with the ``digest`` of each part."""
    if isinstance(value, UserDict):
        return digest(value.data)
    if isinstance(value, ChainMap):
        return digest(value.maps)
    if isinstance(value, (dict, MappingProxyType)):
        return sorted([digest(k), digest(v)] for k, v in value.items())
    if isinstance(value, (list, tuple, deque)):
        return [digest(x) for x in value]
    if isinstance(value, (set, frozenset)):
        return sorted(digest(x) for x in value)
    if isinstance(value, partial):
        return [digest(x) for x in (value.func, value.args, value.keywords)]
    if isinstance(value, re.Pattern):  # its repr is cut
        return [digest(value.pattern), value.flags]
    if isinstance(getattr(value, "__qualname__", None), str):
        return f"{value.__module__}.{value.__qualname__}"
    if hasattr(type(value), "tobytes"):  # an array: its repr is cut
        dtype, shape = getattr(value, "dtype", None), getattr(value, "shape", None)
        has_objects = getattr(dtype, "hasobject", False)  # its bytes are addresses
        content = digest(value.tolist()) if has_objects else sha256_hex(value.tobytes())
        return [str(dtype), str(shape), content]
    if is_dataclass(value) or isinstance(value, SimpleNamespace):
        return digest(_attributes(value))
    text = repr(value)
    if not _ADDRESS.search(text) and str(id(value)) not in text:
        return text
    return digest(_attributes(value)) if callable(value) else None


#: A memory address in a ``repr``; a shorter number is more likely a setting.
_ADDRESS = re.compile(r"\b0x[0-9a-fA-F]{6,}")


def _attributes(value: Any) -> dict[str, Any]:
    """What an object holds, in its ``__dict__`` and in its ``__slots__``."""
    held = {}
    for cls in type(value).__mro__:
        names = vars(cls).get("__slots__", ())
        for name in [names] if isinstance(names, str) else names:
            if name.startswith("__") and not name.endswith("__"):  # a private name
                name = f"_{cls.__name__.lstrip('_')}{name}"
            if name not in ("__dict__", "__weakref__") and hasattr(value, name):
                held[name] = getattr(value, name)
    return {**held, **getattr(value, "__dict__", {})}
