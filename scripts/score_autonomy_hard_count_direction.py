"""Adapt the registered independent verifier to a genuinely empty candidate pool."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts import verify_autonomy_hard_count_direction as frozen
from scripts.verify_autonomy_hard_count_direction import contract_matrix as registered_matrix
from scripts.verify_autonomy_hard_count_direction import grade as registered_grade


def with_empty_pool(points, receipted):
    if len(points):
        return registered_matrix(points, receipted)
    # There are zero mode/pulse observations on both axes. The received weak
    # count still applies to the contract, even with no available hypothesis.
    return (np.empty(points.shape[:2], dtype=bool), np.empty(points.shape[:2], dtype=int),
            sum(reply != 2 for _, _, reply in receipted))


def score(root, cfg, draw, method, entry, replay):
    frozen.contract_matrix = with_empty_pool
    return registered_grade(root, cfg, draw, method, entry, replay)


def main():
    p = ArgumentParser(description=__doc__)
    frozen.arguments(p)
    p.add_argument("--recorded-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    frozen.grade = score
    frozen.audit(p.parse_args())


if __name__ == "__main__":
    main()
