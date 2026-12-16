"""Normalised transliteration, used for retrieval and dictionary keys (never for the prompt text).

* Unicode NFC; the name separator ``—`` (and ``–``) becomes ``-``.
* Excised signs ``<<…>>`` are dropped with their content.
* Other editorial marks are removed and their content kept: ``[ ]``, ``⸢ ⸣``, ``˹ ˺``, ``< >``,
  ``‹ ›``, ``« »``, ``{ }`` and the flags ``? ! * #``.
* Sign values are kept as written (case, accents and subscript indices are significant).
* Break tokens (after removal only ``x``, ``X``, ``.``, ``…`` and ``-``) are dropped.
"""

from __future__ import annotations

import re
import unicodedata

_REMOVE = str.maketrans("", "", "[]⸢⸣˹˺<>‹›«»{}?!*#")
_DASHES = str.maketrans({"—": "-", "–": "-"})
_BREAK = frozenset("xX.…-")
_WS = re.compile(r"\s+")
_EXCISED = re.compile(r"<<.*?>>")
_HYPHENS = re.compile(r"-{2,}")
_GROUP = re.compile(r"^([a-z]{2,3})")


def normalise_token(token: str | None) -> str:
    """One whitespace token with editorial marks removed; empty if it is a break token."""
    if not token:
        return ""
    t = _EXCISED.sub("", unicodedata.normalize("NFC", token))
    t = t.translate(_DASHES).translate(_REMOVE).strip()
    t = _HYPHENS.sub("-", t).strip("-")
    if not t or set(t) <= _BREAK:
        return ""
    return t


def words(text: str | None) -> list[str]:
    """Normalised word tokens of a line or unit text, break tokens dropped."""
    if not text:
        return []
    out = []
    for tok in _WS.split(_EXCISED.sub("", unicodedata.normalize("NFC", text)).strip()):
        t = normalise_token(tok)
        if t:
            out.append(t)
    return out


def normalise(text: str | None) -> str:
    return " ".join(words(text))


def char_ngrams(norm: str, lo: int, hi: int) -> list[str]:
    """Character n-grams (lo..hi) of a normalised text padded with one space each side."""
    s = f" {norm} "
    out = []
    for n in range(lo, hi + 1):
        out.extend(s[i:i + n] for i in range(len(s) - n + 1))
    return out


def language_group(language: str | None) -> str:
    """ORACC language code without its dialect or script suffix (``akk-x-neoass`` -> ``akk``)."""
    if not language:
        return "unknown"
    m = _GROUP.match(language)
    return m.group(1) if m else language
