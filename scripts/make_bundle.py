"""Zip the project source (no data, outputs or virtualenv) for upload to Colab/Kaggle.

Includes every file git tracks or would track (respects .gitignore), so
uncommitted work is included too. The report and slides (docs/) and the
results walkthrough notebook are left out: training does not need them.

    python scripts/make_bundle.py            # -> ecg-synthesis.zip in the project root
"""

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    skip = ("docs/", "notebooks/results_walkthrough.ipynb")
    return sorted(f for f in out.splitlines()
                  if f and (ROOT / f).is_file() and not f.endswith(".zip") and not f.startswith(skip))


def main() -> None:
    dest = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "ecg-synthesis.zip")
    files = project_files()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(ROOT / f, arcname=f"ecg-synthesis/{f}")
    print(f"Wrote {dest} ({len(files)} files, {dest.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
