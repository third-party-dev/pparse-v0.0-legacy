"""Regenerate tests/data/joblib with real joblib (TASK-101). Lab only: never imported by pparse or the tests.

Runs make_samples.py in a python:3.12-slim container (CPU-only wheels from PyPI: joblib, numpy,
scikit-learn, lz4) and copies the .joblib files and manifest.json into tests/data/joblib.
Versions used for the committed fixtures: joblib 1.6.0, numpy 2.5.5, scikit-learn 1.10.0, Python 3.12.12.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parent.parent / "data" / "joblib"


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        subprocess.run(
            [
                "docker", "run", "--rm",
                "-v", f"{HERE / 'make_samples.py'}:/w/make_samples.py:ro",
                "-v", f"{out}:/out",
                "python:3.12-slim",
                "sh", "-c", "pip install -q --no-cache-dir joblib numpy scikit-learn lz4 && python /w/make_samples.py /out",
            ],
            check=True,
        )
        DEST.mkdir(parents=True, exist_ok=True)
        for f in sorted(out.glob("*.joblib")) + [out / "manifest.json"]:
            shutil.copy(f, DEST / f.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
