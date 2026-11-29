"""Iteration 8: nearest-neighbour memorisation and presence-disclosure checks."""

import numpy as np
import pytest

from src.evaluation.privacy import (
    disclosure_scores,
    mean_distance,
    membership_auc,
    memorisation_report,
    nn_distances,
    presence_disclosure,
)


def brute_nn(A, B, exclude_self=False):
    d = np.linalg.norm(A[:, None] - B[None], axis=2)
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    return d.min(1)


def test_nn_distances_match_brute_force_and_chunking():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(37, 16)), rng.normal(size=(50, 16))
    np.testing.assert_allclose(nn_distances(A, B, chunk=8), brute_nn(A, B), rtol=1e-4)
    np.testing.assert_allclose(nn_distances(A, A, exclude_self=True, chunk=5),
                               brute_nn(A, A, exclude_self=True), rtol=1e-4)
    # without exclusion each row finds itself (up to float32 matmul cancellation, ~1e-3;
    # real beat-to-beat distances are several units)
    assert (nn_distances(A, A) < 1e-2).all()


def test_mean_distance_matches_brute_force():
    X = np.random.default_rng(1).normal(size=(40, 8))
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    assert mean_distance(X) == pytest.approx(d.sum() / (40 * 39), rel=1e-4)


def test_memorisation_flags_copies_but_not_fresh_samples():
    rng = np.random.default_rng(2)
    train = rng.normal(size=(300, 32))
    holdout = rng.normal(size=(200, 32))
    copies = train[:100] + rng.normal(scale=1e-3, size=(100, 32))
    fresh = rng.normal(size=(100, 32))
    assert memorisation_report(copies, train, holdout)["copy_rate"] == 1.0
    rep = memorisation_report(fresh, train, holdout)
    assert rep["copy_rate"] < 0.15 and rep["holdout_copy_rate"] < 0.15
    assert rep["dcr_median"] == pytest.approx(rep["holdout_median"], rel=0.1)


def test_disclosure_scores_counts():
    s = disclosure_scores(np.array([0.1, 0.2, 0.9]), np.array([0.15, 0.8, 0.9, 1.0]), threshold=0.5)
    assert s["claimed"] == 3
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["accuracy"] == pytest.approx((2 + 3) / 7)
    assert np.isnan(disclosure_scores(np.ones(3), np.ones(3), 0.1)["precision"])


def test_attack_detects_memorising_generator_and_not_a_fresh_one():
    rng = np.random.default_rng(3)
    members, nonmembers = rng.normal(size=(400, 32)), rng.normal(size=(400, 32))
    leaky = members + rng.normal(scale=0.05, size=members.shape)      # near-copies of the training set
    private = rng.normal(size=(400, 32))                              # same distribution, no copies
    unit = mean_distance(np.r_[members, nonmembers])

    for synth, leaks in ((leaky, True), (private, False)):
        dm, dn = nn_distances(members, synth), nn_distances(nonmembers, synth)
        auc = membership_auc(dm, dn)
        rows = presence_disclosure(dm, dn, rs=[100, 400, 1000], eps_fracs=[0.1, 0.5, 0.9], unit=unit)
        assert {r["r"] for r in rows} == {100, 400}   # r larger than the pool is skipped
        best = max(r["precision"] for r in rows if not np.isnan(r["precision"]))
        if leaks:
            assert auc > 0.99 and best > 0.95
        else:
            assert 0.4 < auc < 0.6 and best < 0.7


def test_membership_auc_bounds():
    assert membership_auc(np.array([0.1, 0.2]), np.array([0.8, 0.9])) == 1.0
    assert membership_auc(np.array([0.8, 0.9]), np.array([0.1, 0.2])) == 0.0
