"""Download the MIT-BIH Arrhythmia Database (signals + reference annotations).

Usage:
    python scripts/download_data.py            # fetch missing records only
    python scripts/download_data.py --overwrite
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.mitbih import (  # noqa: E402
    ALL_RECORDS,
    download_mitdb,
    missing_records,
    verify_checksums,
)
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_dir = load_config(args.config)["paths"]["raw_data"]
    fetched = download_mitdb(raw_dir, overwrite=args.overwrite)
    still_missing = missing_records(raw_dir)
    print(f"Downloaded {len(fetched)} record(s) into {raw_dir}")
    print(f"{len(ALL_RECORDS) - len(still_missing)}/{len(ALL_RECORDS)} records present")
    if still_missing:
        sys.exit(f"Missing records: {still_missing}  (re-run to retry)")

    bad = verify_checksums(raw_dir)
    if bad:
        sys.exit(f"Checksum mismatch for {bad}; delete them and re-run")
    print("All files match PhysioNet SHA-256 checksums")


if __name__ == "__main__":
    main()
