"""Iteration 1: checks on the downloaded MIT-BIH data (skipped if not downloaded)."""

import numpy as np
import pytest

from src.data.mitbih import ALL_RECORDS, missing_records, read_annotations, read_signal, record_leads
from src.data.stats import record_class_counts, split_class_counts
from src.utils.config import load_split

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def per_record(raw_dir, cfg):
    return record_class_counts(raw_dir, load_split(cfg))


def test_all_48_records_present(raw_dir):
    assert len(ALL_RECORDS) == 48
    assert missing_records(raw_dir) == []


def test_every_used_record_has_mlii(raw_dir, cfg):
    split = load_split(cfg)
    for rec in split["train"] + split["validation"] + split["test"]:
        assert "MLII" in record_leads(raw_dir, rec), rec


def test_record_114_has_swapped_channels(raw_dir):
    """MLII is channel 1 in record 114, so leads must be selected by name."""
    assert record_leads(raw_dir, "114")[1] == "MLII"


def test_read_signal_mlii(raw_dir):
    sig, fs = read_signal(raw_dir, "100", "MLII")
    assert fs == 360
    assert sig.shape == (650000,)  # 30 min 05.6 s at 360 Hz
    assert np.isfinite(sig).all()


def test_annotations_sorted_and_in_range(raw_dir):
    samples, symbols = read_annotations(raw_dir, "100")
    assert len(samples) == len(symbols)
    assert np.all(np.diff(samples) >= 0)
    assert samples.min() >= 0 and samples.max() < 650000


def test_used_splits_have_no_paced_beats(per_record):
    """Paced beats ('/', 'f') belong to Q; only the excluded paced records should have many."""
    used = per_record[per_record.split != "excluded"]
    assert used["Q"].sum() < 50


def test_every_split_has_all_three_target_classes(per_record):
    agg = split_class_counts(per_record)
    for part in ("train", "validation", "test"):
        for c in ("N", "S", "V"):
            assert agg.loc[part, c] > 0, f"{part} has no {c} beats"


def test_standard_ds1_ds2_counts(per_record):
    """Totals match the counts reported for the de Chazal DS1/DS2 protocol."""
    is_ds1 = per_record.split.isin(["train", "validation"]) & (per_record.record != "202")
    is_ds2 = (per_record.split == "test") | (per_record.record == "202")
    ds1 = per_record[is_ds1][["N", "S", "V", "F"]].sum().to_dict()
    ds2 = per_record[is_ds2][["N", "S", "V", "F"]].sum().to_dict()
    assert ds1 == EXPECTED_DS1
    assert ds2 == EXPECTED_DS2


# de Chazal, O'Dwyer & Reilly (2004), IEEE TBME 51(7), Table I.
EXPECTED_DS1 = {"N": 45866, "S": 944, "V": 3788, "F": 415}
EXPECTED_DS2 = {"N": 44259, "S": 1837, "V": 3221, "F": 388}


def test_project_split_counts(per_record):
    """Counts for the project split (202 moved into train). Guards against silent changes."""
    agg = split_class_counts(per_record)
    assert agg.loc["train", ["N", "S", "V"]].tolist() == [38322, 791, 2617]
    assert agg.loc["validation", ["N", "S", "V"]].tolist() == [9605, 208, 1190]
    assert agg.loc["test", ["N", "S", "V"]].tolist() == [42198, 1782, 3202]
