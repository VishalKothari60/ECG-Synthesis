"""Per-record and per-split AAMI class statistics."""

from __future__ import annotations

import pandas as pd

from src.data.aami import AAMI_CLASSES, count_aami
from src.data.mitbih import read_annotations, record_leads

SPLITS = ("train", "validation", "test", "excluded")


def record_class_counts(raw_dir, split: dict) -> pd.DataFrame:
    """One row per record: split, leads and the count of each AAMI class."""
    rows = []
    for part in SPLITS:
        for rec in split[part]:
            _, symbols = read_annotations(raw_dir, rec)
            counts = count_aami(symbols)
            rows.append({
                "record": rec,
                "split": part,
                "leads": "+".join(record_leads(raw_dir, rec)),
                **{c: counts[c] for c in AAMI_CLASSES},
            })
    df = pd.DataFrame(rows).sort_values("record").reset_index(drop=True)
    df["total"] = df[list(AAMI_CLASSES)].sum(axis=1)
    return df


def split_class_counts(per_record: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-record counts by split, with class percentages for N/S/V."""
    cols = list(AAMI_CLASSES) + ["total"]
    agg = per_record.groupby("split")[cols].sum().reindex(list(SPLITS))
    agg["n_records"] = per_record.groupby("split").size().reindex(list(SPLITS))
    nsv = agg[["N", "S", "V"]].sum(axis=1)
    for c in ("N", "S", "V"):
        agg[f"{c}_%"] = (100 * agg[c] / nsv).round(2)
    return agg
