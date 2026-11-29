"""Privacy checks for synthetic beats.

Two families of checks, all with Euclidean distance on [-1, 1] min-max beats
(the generators' output scale):

1. Nearest-neighbour memorisation (distance to closest record, DCR).
   For every synthetic beat, the distance to its nearest *training* beat. It is
   compared with two real reference distributions:
     - within-train: each training beat to its nearest *other* training beat
       (beats of the same patient are near-duplicates, so this is the
       "copy" scale), and
     - holdout: each unseen-patient beat to its nearest training beat.
   ``copy_rate`` is the share of synthetic beats closer to a training beat than
   the 5th percentile of the within-train distances, i.e. beats that are as close
   to a training record as a near-duplicate from the same recording.

2. Presence disclosure / membership inference (Delaney et al. 2019, Sec. 3.8,
   following Choi et al. 2017). ``r`` records are drawn from the generator's
   training set (members) and ``r`` from unseen patients (non-members). A record
   is claimed to be a member if some synthetic beat lies within
   ``eps * mean pairwise distance``. Precision ~0.5 means the attack is
   uninformative. ``membership_auc`` is the threshold-free version: ROC AUC of
   the score -(distance to the nearest synthetic beat).
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def nn_distances(A, B, k: int = 1, exclude_self: bool = False, chunk: int = 1024) -> np.ndarray:
    """Distance from each row of A to its k-th nearest row of B (Euclidean).

    ``exclude_self``: A and B are the same array; ignore each row's zero distance
    to itself (the nearest *other* row is returned).
    """
    a = torch.as_tensor(np.asarray(A), dtype=torch.float32).flatten(1)
    b = torch.as_tensor(np.asarray(B), dtype=torch.float32).flatten(1)
    out = []
    for i in range(0, len(a), chunk):
        d = torch.cdist(a[i:i + chunk], b)
        if exclude_self:  # mask each row's distance to itself
            idx = torch.arange(i, min(i + chunk, len(a)))
            d[torch.arange(len(idx)), idx] = float("inf")
        out.append(d.topk(k, dim=1, largest=False).values[:, -1])
    return torch.cat(out).numpy().astype(np.float64)


def mean_distance(X, n: int = 2000, seed: int = 0) -> float:
    """Mean Euclidean distance between all pairs of (a sample of) X: the paper's threshold unit."""
    X = np.asarray(X)
    if len(X) > n:
        X = X[np.random.default_rng(seed).choice(len(X), n, replace=False)]
    d = torch.cdist(torch.as_tensor(X, dtype=torch.float32).flatten(1),
                    torch.as_tensor(X, dtype=torch.float32).flatten(1))
    m = len(X)
    return float(d.sum() / (m * (m - 1)))


# --- memorisation ---------------------------------------------------------------------

def memorisation_report(synthetic, train, holdout, copy_quantile: float = 0.05) -> dict:
    """DCR statistics of synthetic beats against the training beats, with real references."""
    dcr_syn = nn_distances(synthetic, train)
    dcr_within = nn_distances(train, train, exclude_self=True)
    dcr_hold = nn_distances(holdout, train)
    copy_thr = float(np.quantile(dcr_within, copy_quantile))
    return {
        "dcr_median": float(np.median(dcr_syn)),
        "dcr_p05": float(np.quantile(dcr_syn, 0.05)),
        "within_train_median": float(np.median(dcr_within)),
        "holdout_median": float(np.median(dcr_hold)),
        "copy_threshold": copy_thr,
        "copy_rate": float((dcr_syn < copy_thr).mean()),
        "holdout_copy_rate": float((dcr_hold < copy_thr).mean()),
    }


# --- presence disclosure --------------------------------------------------------------

def disclosure_scores(d_members: np.ndarray, d_nonmembers: np.ndarray, threshold: float) -> dict:
    """Claim 'member' when the nearest synthetic beat is within ``threshold``."""
    tp = int((d_members <= threshold).sum())
    fp = int((d_nonmembers <= threshold).sum())
    fn = len(d_members) - tp
    tn = len(d_nonmembers) - fp
    claimed = tp + fp
    return {
        "precision": tp / claimed if claimed else float("nan"),
        "recall": tp / len(d_members),
        "accuracy": (tp + tn) / (len(d_members) + len(d_nonmembers)),
        "claimed": claimed,
    }


def presence_disclosure(d_members: np.ndarray, d_nonmembers: np.ndarray, rs, eps_fracs,
                        unit: float, repeats: int = 10, seed: int = 0) -> list[dict]:
    """Sweep r (records known to the attacker from each set) and eps (fraction of ``unit``).

    ``d_members`` / ``d_nonmembers``: precomputed distances of each candidate record to its
    nearest synthetic beat; each repeat samples r of each without replacement.
    Precision is averaged over the repeats in which at least one record was claimed.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for r in rs:
        if r > min(len(d_members), len(d_nonmembers)):
            continue
        draws = [(rng.choice(d_members, r, replace=False), rng.choice(d_nonmembers, r, replace=False))
                 for _ in range(repeats)]
        for eps in eps_fracs:
            reps = [disclosure_scores(m, n, eps * unit) for m, n in draws]
            prec = [x["precision"] for x in reps if not np.isnan(x["precision"])]
            rows.append({"r": int(r), "eps": float(eps),
                         "precision": float(np.mean(prec)) if prec else float("nan"),
                         "recall": float(np.mean([x["recall"] for x in reps])),
                         "accuracy": float(np.mean([x["accuracy"] for x in reps]))})
    return rows


def membership_auc(d_members: np.ndarray, d_nonmembers: np.ndarray) -> float:
    """ROC AUC of 'closer to a synthetic beat => member'. 0.5 = no leakage."""
    y = np.r_[np.ones(len(d_members)), np.zeros(len(d_nonmembers))]
    return float(roc_auc_score(y, -np.r_[d_members, d_nonmembers]))
