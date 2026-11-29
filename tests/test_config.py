"""Iteration 0: config loading, split file sanity and seeding."""

import numpy as np
import pytest
import torch

from src.utils.config import PROJECT_ROOT, load_config, load_split, set_seed

# Standard de Chazal et al. (2004) inter-patient protocol
DS1 = {"101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"}
DS2 = {"100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"}
PACED = {"102", "104", "107", "217"}


def test_config_loads_and_paths_absolute():
    cfg = load_config()
    assert cfg["seed"] == 42
    for p in cfg["paths"].values():
        assert p.is_absolute()
        assert str(p).startswith(str(PROJECT_ROOT))
    assert cfg["data"]["beat_length"] == 256
    assert cfg["data"]["classes"] == ["N", "S", "V"]


def test_paths_not_resolved_through_symlinks(tmp_path, monkeypatch):
    """On Colab ``outputs`` is a symlink to Google Drive; config paths must stay in the project."""
    import src.utils.config as config_mod

    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    target = tmp_path / "drive_outputs"
    target.mkdir()
    try:
        (project / "outputs").symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("creating symlinks is not permitted on this machine")
    cfg_file = project / "configs" / "c.yaml"
    cfg_file.write_text("seed: 1\npaths:\n  results: outputs/results\n", encoding="utf-8")
    monkeypatch.setattr(config_mod, "PROJECT_ROOT", project)

    p = config_mod.load_config(cfg_file)["paths"]["results"]
    assert p.is_absolute() and p == project / "outputs" / "results"
    p.mkdir(parents=True)
    assert (target / "results").is_dir()  # writes still reach the link target


def test_split_has_no_overlap():
    split = load_split(load_config())
    sets = {k: set(split[k]) for k in ("train", "validation", "test", "excluded")}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not sets[a] & sets[b], f"{a} and {b} overlap: {sets[a] & sets[b]}"


def test_split_covers_all_48_records():
    split = load_split(load_config())
    all_records = set().union(*(split[k] for k in ("train", "validation", "test", "excluded")))
    assert len(all_records) == 48
    assert all_records == DS1 | DS2 | PACED


def test_paced_records_excluded():
    split = load_split(load_config())
    assert set(split["excluded"]) == PACED


def test_same_patient_records_stay_together():
    """201 and 202 come from the same subject, so they must share a partition."""
    split = load_split(load_config())
    part = {r: k for k in ("train", "validation", "test") for r in split[k]}
    groups = {}
    for rec, pid in split["patient_grouping"].items():
        groups.setdefault(pid, set()).add(part[rec])
    for pid, parts in groups.items():
        assert len(parts) == 1, f"{pid} spans partitions {parts}"


def test_train_val_drawn_from_ds1_test_from_ds2():
    split = load_split(load_config())
    # Documented deviation: 202 moved from DS2 to train because it shares a patient with 201.
    assert set(split["train"]) | set(split["validation"]) == DS1 | {"202"}
    assert set(split["test"]) == DS2 - {"202"}


def test_set_seed_reproducible():
    set_seed(123)
    a = (np.random.rand(3), torch.rand(3))
    set_seed(123)
    b = (np.random.rand(3), torch.rand(3))
    assert np.allclose(a[0], b[0])
    assert torch.equal(a[1], b[1])
