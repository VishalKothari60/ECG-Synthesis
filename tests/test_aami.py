"""Iteration 1: AAMI class mapping (no data needed)."""

import pytest

from src.data.aami import AAMI_CLASSES, AAMI_GROUPS, SYMBOL_TO_AAMI, count_aami, to_aami


@pytest.mark.parametrize("symbol,expected", [
    ("N", "N"), ("L", "N"), ("R", "N"), ("e", "N"), ("j", "N"),
    ("A", "S"), ("a", "S"), ("J", "S"), ("S", "S"),
    ("V", "V"), ("E", "V"),
    ("F", "F"),
    ("/", "Q"), ("f", "Q"), ("Q", "Q"),
])
def test_beat_symbols_map_to_aami(symbol, expected):
    assert to_aami(symbol) == expected


@pytest.mark.parametrize("symbol", ["+", "~", "|", "!", "x", "[", "]", '"', "p", "t", "u", "`", "'", "^", "s", "T", "*", "D", "="])
def test_non_beat_annotations_ignored(symbol):
    assert to_aami(symbol) is None


def test_groups_are_disjoint():
    all_syms = [s for syms in AAMI_GROUPS.values() for s in syms]
    assert len(all_syms) == len(set(all_syms)) == len(SYMBOL_TO_AAMI)


def test_count_aami_skips_non_beats_and_reports_all_classes():
    counts = count_aami(["N", "N", "+", "A", "V", "~", "E", "L", "/"])
    assert dict(counts) == {"N": 3, "S": 1, "V": 2, "F": 0, "Q": 1}
    assert set(counts) == set(AAMI_CLASSES)
