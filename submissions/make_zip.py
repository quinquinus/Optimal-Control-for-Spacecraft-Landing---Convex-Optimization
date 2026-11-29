"""Builds q5_submission.zip (repository root), ready to upload on Codabench, and tests it.

Content: submission.py, q5_ctrl.py, q5_socp.py and the `lander` package.
Run from the repository root:
    python submissions/make_zip.py
"""
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "q5_submission.zip"
FILES = ["submission.py", "q5_ctrl.py", "q5_socp.py"]


def build():
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(ROOT / "submissions" / f, f)
        for p in sorted((ROOT / "lander").glob("*.py")):
            z.write(p, p.relative_to(ROOT).as_posix())


def smoke_test():
    """Unzip in a fresh folder and fly one episode with the unzipped submission."""
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(ZIP).extractall(tmp)
        run = subprocess.run([sys.executable, "-m", "lander.evaluate", "--policy", str(Path(tmp) / "submission.py"),
                              "--split", "train", "--n", "1", "--scenarios", "S01", "--processes", "1"],
                             capture_output=True, text=True, cwd=ROOT)
        if run.returncode != 0:
            sys.exit("smoke test failed:\n" + run.stderr[-2000:])
        print(run.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    build()
    smoke_test()
    print(f"{ZIP.name}: {ZIP.stat().st_size / 1024:.0f} kB, {len(zipfile.ZipFile(ZIP).namelist())} files")
