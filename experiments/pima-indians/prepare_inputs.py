"""Verify a locally supplied Section 7.2 CSV and prepare it for age_tilts.py."""
import argparse
import hashlib
from pathlib import Path
import tempfile


PAPER_SHA256 = "698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72"


def prepare(source, run):
    # Restore the paper's CSV line endings. The checksum covers the header, every
    # recorded value, and the order of all 768 patients.
    data = b"\r\n".join(source.read_bytes().splitlines())
    if hashlib.sha256(data).hexdigest() != PAPER_SHA256:
        raise ValueError("The supplied CSV does not match the original Section 7.2 input")
    run.mkdir(parents=True, exist_ok=True)
    target = run / "diabetes.csv"
    if target.exists():
        if target.read_bytes() != data:
            raise FileExistsError(f"{target} already exists with different bytes")
    else:
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            staged = Path(tmp) / "diabetes.csv"
            staged.write_bytes(data)
            staged.replace(target)
    print(f"{PAPER_SHA256}  {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Your local copy of the original nine-column CSV")
    parser.add_argument("run", type=Path, help="Directory for the verified diabetes.csv")
    args = parser.parse_args()
    prepare(args.source, args.run)
