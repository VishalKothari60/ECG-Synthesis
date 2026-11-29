"""Downloading and reading MIT-BIH Arrhythmia Database records with wfdb."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import wfdb

# All 48 records of the database (PhysioNet mitdb 1.0.0)
ALL_RECORDS: tuple[str, ...] = (
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
)

RECORD_EXTENSIONS = (".dat", ".hea", ".atr")


def missing_records(raw_dir: str | Path, records=ALL_RECORDS) -> list[str]:
    """Return records whose .dat/.hea/.atr files are not all present in raw_dir."""
    raw_dir = Path(raw_dir)
    return [
        r for r in records
        if not all((raw_dir / f"{r}{ext}").exists() for ext in RECORD_EXTENSIONS)
    ]


def download_mitdb(
    raw_dir: str | Path,
    records=ALL_RECORDS,
    overwrite: bool = False,
    retries: int = 4,
    backoff: float = 5.0,
) -> list[str]:
    """Download the given records (signals + 'atr' annotations) from PhysioNet.

    Records are fetched one at a time with retries, so a transient server error
    (PhysioNet occasionally returns 502) does not abort the whole download.
    Only records that are missing locally are fetched unless ``overwrite`` is set.
    Returns the list of records that were downloaded.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    todo = list(records) if overwrite else missing_records(raw_dir, records)
    done = []
    for rec in todo:
        files = [f"{rec}{ext}" for ext in RECORD_EXTENSIONS]
        for attempt in range(1, retries + 1):
            try:
                wfdb.dl_files("mitdb", dl_dir=str(raw_dir), files=files, overwrite=overwrite)
                done.append(rec)
                break
            except Exception as err:  # network errors surface as several types
                if attempt == retries:
                    print(f"  {rec}: giving up after {retries} attempts ({err})")
                else:
                    time.sleep(backoff * attempt)
    return done


CHECKSUM_URL = "https://physionet.org/files/mitdb/1.0.0/SHA256SUMS.txt"


def verify_checksums(raw_dir: str | Path, records=ALL_RECORDS) -> list[str]:
    """Compare local files with PhysioNet's published SHA-256 sums.

    Returns the names of files that are missing or whose hash does not match.
    """
    import hashlib
    import urllib.request

    with urllib.request.urlopen(CHECKSUM_URL, timeout=60) as resp:
        lines = resp.read().decode().splitlines()
    expected = {name: digest for digest, name in (ln.split() for ln in lines if ln.strip())}

    raw_dir = Path(raw_dir)
    bad = []
    for rec in records:
        for ext in RECORD_EXTENSIONS:
            name = f"{rec}{ext}"
            path = raw_dir / name
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(name):
                bad.append(name)
    return bad


def read_annotations(raw_dir: str | Path, record: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (sample indices, symbols) of the reference 'atr' annotations."""
    ann = wfdb.rdann(str(Path(raw_dir) / record), "atr")
    return np.asarray(ann.sample), np.asarray(ann.symbol)


def read_signal(raw_dir: str | Path, record: str, lead: str = "MLII") -> tuple[np.ndarray, int]:
    """Return (signal in mV, sampling rate) for one lead, selected by name.

    Selecting by name matters: in record 114 the two channels are swapped,
    so MLII is not always channel 0.
    """
    rec = wfdb.rdrecord(str(Path(raw_dir) / record))
    if lead not in rec.sig_name:
        raise KeyError(f"Record {record} has no lead {lead} (leads: {rec.sig_name})")
    idx = rec.sig_name.index(lead)
    return rec.p_signal[:, idx].astype(np.float32), int(rec.fs)


def record_leads(raw_dir: str | Path, record: str) -> list[str]:
    """Return the lead names of a record (reads the header only)."""
    return list(wfdb.rdheader(str(Path(raw_dir) / record)).sig_name)
