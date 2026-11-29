"""Mapping of MIT-BIH beat annotation symbols to AAMI EC57 heartbeat classes.

AAMI groups (ANSI/AAMI EC57, as used by de Chazal et al. 2004):
    N  normal and bundle-branch-block beats:   N, L, R, e, j
    S  supraventricular ectopic beats:         A, a, J, S
    V  ventricular ectopic beats:              V, E
    F  fusion of ventricular and normal beats: F
    Q  paced / unclassifiable beats:           /, f, Q

Every other symbol in the annotation files (rhythm changes '+', noise '~',
artefacts '|', flutter waves '!', non-conducted P waves 'x', etc.) marks
something that is not a heartbeat and is ignored.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

AAMI_GROUPS: dict[str, tuple[str, ...]] = {
    "N": ("N", "L", "R", "e", "j"),
    "S": ("A", "a", "J", "S"),
    "V": ("V", "E"),
    "F": ("F",),
    "Q": ("/", "f", "Q"),
}

SYMBOL_TO_AAMI: dict[str, str] = {
    sym: cls for cls, syms in AAMI_GROUPS.items() for sym in syms
}

AAMI_CLASSES: tuple[str, ...] = tuple(AAMI_GROUPS)


def to_aami(symbol: str) -> str | None:
    """Return the AAMI class for a beat symbol, or ``None`` for non-beat annotations."""
    return SYMBOL_TO_AAMI.get(symbol)


def count_aami(symbols: Iterable[str]) -> Counter:
    """Count AAMI classes in a sequence of annotation symbols (non-beats skipped)."""
    counts: Counter = Counter({c: 0 for c in AAMI_CLASSES})
    for s in symbols:
        cls = to_aami(s)
        if cls is not None:
            counts[cls] += 1
    return counts
