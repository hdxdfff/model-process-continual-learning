"""Grade signed evidence independently, then use canonical decimal rounding in the ledger."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts import verify_autonomy_direction_credit as verifier
from scripts.autonomy_direction_credit import confidence, update_credit
from scripts.run_autonomy_direction_credit import EQUAL, RANDOM, RESET, RULE, SINGLE


independent_update = verifier.update
independent_preferences = verifier.preferences
sealed_grade = verifier.grade


def compared_update(old, probabilities, bit):
    formula = independent_update(old, probabilities, bit)
    standard = update_credit(old, probabilities, bit)
    np.testing.assert_allclose(formula, standard, atol=1.1e-12, rtol=0.)
    return standard


def compared_preferences(mode, clock, purpose, seed, credit):
    formula = independent_preferences(mode, clock, purpose, seed, credit)
    if mode in (EQUAL, RANDOM, RULE, SINGLE):
        return formula
    standard = confidence(credit[1] if mode == RESET else credit[0]).tolist()
    np.testing.assert_allclose(formula, standard, atol=1.1e-12, rtol=0.)
    return standard


def grade(*arguments):
    # Compare the Python scalar formula before each normalization. Carry the
    # canonical decimal forward so one rounding tick cannot alter later events.
    verifier.update = compared_update
    verifier.preferences = compared_preferences
    return sealed_grade(*arguments)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    verifier.arguments(parser)
    parser.add_argument("--recorded-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    verifier.grade = grade
    verifier.audit(parser.parse_args())
