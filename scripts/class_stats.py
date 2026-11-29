"""Compute AAMI class statistics per record and per patient-level split.

Writes outputs/results/class_counts_per_record.csv and
outputs/results/class_counts_per_split.csv, and prints the split summary.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.stats import record_class_counts, split_class_counts  # noqa: E402
from src.utils.config import ensure_dirs, load_config, load_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    per_record = record_class_counts(cfg["paths"]["raw_data"], load_split(cfg))
    per_split = split_class_counts(per_record)

    out = cfg["paths"]["results"]
    per_record.to_csv(out / "class_counts_per_record.csv", index=False)
    per_split.to_csv(out / "class_counts_per_split.csv")
    print(per_split.to_string())
    print(f"\nSaved CSVs to {out}")


if __name__ == "__main__":
    main()
