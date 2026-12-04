"""Replay the frozen numerical and physical checks with their omitted gzip reader."""

from argparse import ArgumentParser
from pathlib import Path
from runpy import run_path
import sys

from scripts import verify_autonomy_late_conditional_receipts as frozen
from scripts.run_autonomy_composed_multisuffix import load_gzip


# The source hash in all sealed methods covers the original audit module.
# Supply its missing dependency without rewriting source, seeds, or observations.
frozen.load_gzip = load_gzip


if __name__ == "__main__":
    if sys.argv[1:2] == ["--prototype"]:
        sys.argv = sys.argv[2:]
        run_path(sys.argv[0], run_name="__main__")
    else:
        p = ArgumentParser(description=__doc__)
        frozen.arguments(p)
        p.add_argument("--out",type=Path,required=True)
        p.add_argument("--mechanism",type=Path)
        p.add_argument("--recorded-only", action="store_true")
        p.add_argument("--seal-fit", action="store_true")
        frozen.audit(p.parse_args())
