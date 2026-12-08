"""Render paper Figures 2–4 (arXiv v1) from the saved estimates and bootstrap results."""
import argparse
from pathlib import Path
import subprocess
import sys


EXPERIMENTS = {
    "1": ("simple-mean", "plot_rerun.py"),
    "2": ("pima-indians", "plot_age_tilts.py"),
    "3": ("cifar10", "plot_class_tilts.py"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=["all", *EXPERIMENTS], default="all", nargs="?",
                        help="experiment ID: 1, 2, and 3 render paper Figures 2, 3, and 4")
    parser.add_argument("--output-dir", type=Path,
                        help="write one subdirectory per experiment under this directory")
    args = parser.parse_args()
    experiments = Path(__file__).resolve().parent / "experiments"
    for number in EXPERIMENTS if args.figure == "all" else [args.figure]:
        name, script = EXPERIMENTS[number]
        folder = experiments / name
        output = args.output_dir / name if args.output_dir else folder / "output"
        subprocess.run([sys.executable, folder / script, folder / "results", output], check=True)
        print(f"Paper Figure {int(number) + 1} written to {output}", flush=True)


if __name__ == "__main__":
    main()
