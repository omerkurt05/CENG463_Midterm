"""Write a compact hardware/software summary to results/environment.txt.

Run from the project root:
    python src/env_info.py
The exam requires this summary in the submission and the report.
"""
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT, SEED  # noqa: E402

PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "jupyter", "ipykernel"]


def main() -> None:
    lines = [
        f"OS: {platform.platform()}",
        f"CPU: {platform.processor() or platform.machine()} ({os.cpu_count()} logical cores)",
        f"Python: {sys.version.split()[0]}",
        f"Global random seed: {SEED}",
    ]
    for pkg in PACKAGES:
        try:
            lines.append(f"{pkg}: {version(pkg)}")
        except PackageNotFoundError:
            lines.append(f"{pkg}: not installed")
    out = ROOT / "results" / "environment.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
