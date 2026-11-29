"""Iteration 2: checks on the processed beat files (skipped if not built)."""

import numpy as np
import pytest

from src.data.aami import count_aami
from src.data.dataset import build_record, load_split_beats, split_path
from src.data.mitbih import read_annotations
from src.utils.config import load_split

pytestmark = pytest.mark.data
SPLITS = ("train", "validation", "test")


@pytest.fixture(scope="module")
def processed(cfg, raw_dir):
    pdir = cfg["paths"]["processed_data"]
    if not all(split_path(pdir, s).exists() for s in SPLITS):
        pytest.skip("Processed beats missing; run scripts/build_dataset.py")
    return {s: load_split_beats(pdir, s, normalization=None) for s in SPLITS}


def test_shapes_dtypes_and_finite(processed, cfg):
    L = cfg["data"]["beat_length"]
    for s, d in processed.items():
        n = len(d["y"])
        assert d["X"].shape == (n, L) and d["X"].dtype == np.float32
        for k in ("record", "sample", "symbol", "rr_pre", "rr_post", "rr_local"):
            assert len(d[k]) == n, (s, k)
        assert np.isfinite(d["X"]).all()
        assert set(np.unique(d["y"])) == {0, 1, 2}
        assert (d["rr_pre"] > 0).all() and (d["rr_post"] > 0).all()


def test_records_match_patient_split(processed, cfg):
    split = load_split(cfg)
    for s, d in processed.items():
        assert set(np.unique(d["record"])) == set(split[s])


def test_no_record_shared_between_splits(processed):
    recs = {s: set(np.unique(d["record"])) for s, d in processed.items()}
    assert not recs["train"] & recs["validation"]
    assert not recs["train"] & recs["test"]
    assert not recs["validation"] & recs["test"]


def test_counts_equal_annotations_minus_edge_drops(processed, cfg, raw_dir):
    split = load_split(cfg)
    for s, d in processed.items():
        expected = np.zeros(3, dtype=int)
        for rec in split[s]:
            c = count_aami(read_annotations(raw_dir, rec)[1])
            expected += [c["N"], c["S"], c["V"]]
        got = np.bincount(d["y"], minlength=3)
        dropped = int(d["n_dropped_edge"])
        assert expected.sum() - got.sum() == dropped
        assert dropped < 50  # only first/last beats of records


def test_r_peak_aligned_at_window_before(processed, cfg):
    wb = cfg["data"]["window_before"]
    X, y = processed["train"]["X"], processed["train"]["y"]
    offset = np.abs(np.abs(X).argmax(1) - wb)
    assert np.median(offset[y == 0]) <= 2
    assert (offset[y == 0] <= 10).mean() > 0.95


def test_symbols_consistent_with_labels(processed):
    allowed = {0: set("NLRej"), 1: set("AaJS"), 2: set("VE")}
    for d in processed.values():
        for c, syms in allowed.items():
            assert set(np.unique(d["symbol"][d["y"] == c])) <= syms


def test_build_record_selects_mlii_for_record_114(cfg, raw_dir):
    """Record 114 has MLII on channel 1; beats must come from MLII, not V5."""
    out = build_record(raw_dir, "114", cfg["data"])
    wb = cfg["data"]["window_before"]
    normal = out["X"][out["y"] == 0]
    # MLII normal beats in 114 are upright: R-peak is the positive maximum
    assert np.median(normal[:, wb]) > 0
    assert np.median(np.abs(normal.argmax(1) - wb)) <= 3


def test_load_split_applies_normalisation(cfg, processed):
    d = load_split_beats(cfg["paths"]["processed_data"], "validation", "zscore")
    np.testing.assert_allclose(d["X"].mean(1), 0, atol=1e-4)
