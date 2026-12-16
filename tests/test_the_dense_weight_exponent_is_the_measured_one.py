"""The dense-weight exponent in POW_SPEC.md did not follow from its own arithmetic.

MEASURED 2026-12-16 at 17925e4 (research/chitin-mq), docs/POW_SPEC.md blob
86a87462 and pqmine/decoupled.py blob 751d5340.

docs/POW_SPEC.md ("Why w_max = 32, not larger") read:

    expected number of solutions is `2^{238.6 - 256} = 2^{-17}` -- essentially
    every header unsolvable.

pqmine/decoupled.py's module docstring repeated `E[solutions] = 2^-17`.

By value from pqmine.calibration:

    log2_binom(512, 460)                = 238.5507   (doc printed 238.6, ok)
    log2_expected_solutions(512,256,460) = -17.4493  (doc printed -17)

238.6 - 256 is -17.4, not -17: the sentence contradicted itself by 0.4 bits,
and neither copy carried the -17.45 the code computes. Both copies now state
2^{238.55 - 256} = 2^{-17.45} and 2^-17.45, and the pin derives both numbers
from the calibration code rather than restating them.

WHY IT IS ON THIS LANE'S STANDARD: the dense-weight finding is what retired
w = K and fixed w_max = 32. A reader checking the survivor is told an exponent
that is 0.45 bits off and not what the printed subtraction yields; an
independent implementation writing the same doc would disagree with it.

THIS FILE PINS
  1. POW_SPEC states `2^{X - 256} = 2^{-Y}` with X the rounded log2_binom(512,460)
     and Y the rounded |log2_expected_solutions(512,256,460)|, to 2 decimals;
  2. the subtraction inside the sentence is internally consistent (X - 256 == -Y);
  3. decoupled.py's docstring states the same 2^-17.45;
  4. anti-vacuity: a different (n, w) moves the live number, so the arm reads a
     calculation and not a literal;
  5. by-value controls on pre-fix blobs 86a87462 and 751d5340: the same reader
     finds 238.6 / -17 and 2^-17, and the internal consistency check FAILS on
     the pre-fix text (defect present, not a story);
  6. mutation: perturbing one digit is caught.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pqmine.calibration import log2_binom, log2_expected_solutions  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
POW_SPEC = REPO_ROOT / "docs" / "POW_SPEC.md"
DECOUPLED = REPO_ROOT / "pqmine" / "decoupled.py"

PRE_FIX_POW_SPEC_BLOB = "86a87462054ad2b13d19306a304c5941019f2f07"
PRE_FIX_DECOUPLED_BLOB = "751d5340d4b2d87d5e6bd6b3afcf0cc3217b1047"

N = 512
SYNDROME = 256
W = 460

MINUS = "\u2212"  # the U+2212 minus the doc uses inside `2^{...}`


def _blob(sha: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", sha],
        capture_output=True,
    )
    assert out.returncode == 0, "git cat-file blob %s failed: %s" % (
        sha,
        out.stderr.decode(errors="replace"),
    )
    return out.stdout.decode("utf-8", errors="replace")


def _pow_spec_exponents(t: str):
    """(X, Y) from `2^{X - 256} = 2^{-Y}`, or None when the sentence moved."""
    m = re.search(
        r"`2\^\{([0-9.]+) " + MINUS + r" 256\} = 2\^\{" + MINUS + r"([0-9.]+)\}`",
        t,
    )
    return (float(m.group(1)), float(m.group(2))) if m else None


def _decoupled_exponent(t: str):
    m = re.search(r"E\[solutions\] = 2\^-([0-9.]+)", t)
    return float(m.group(1)) if m else None


def _live():
    x = round(log2_binom(N, W), 2)
    y = round(-log2_expected_solutions(N, SYNDROME, W), 2)
    return x, y


def test_the_pow_spec_exponent_is_the_measured_one():
    t = POW_SPEC.read_text(encoding="utf-8")
    got = _pow_spec_exponents(t)
    assert got is not None, "POW_SPEC.md no longer carries `2^{X - 256} = 2^{-Y}`"
    x, y = _live()
    assert got == (x, y), "POW_SPEC states %s, the code computes %s" % (got, (x, y))


def test_the_subtraction_in_the_sentence_is_consistent():
    x, y = _live()
    assert round(x - 256, 2) == -y, (
        "the sentence's own arithmetic: %s - 256 != -%s" % (x, y)
    )
    t = POW_SPEC.read_text(encoding="utf-8")
    gx, gy = _pow_spec_exponents(t)
    assert round(gx - 256, 2) == -gy, (
        "POW_SPEC prints %s - 256 and -%s: internally inconsistent" % (gx, gy)
    )


def test_decoupled_docstring_states_the_same_exponent():
    t = DECOUPLED.read_text(encoding="utf-8")
    got = _decoupled_exponent(t)
    assert got is not None, "decoupled.py docstring no longer states E[solutions] = 2^-X"
    _x, y = _live()
    assert got == y, "decoupled.py states 2^-%s, the code computes 2^-%s" % (got, y)


def test_anti_vacuity_a_different_weight_moves_the_number():
    other_binom = round(log2_binom(N, 52), 2)  # same by symmetry, different path
    other_exp = round(-log2_expected_solutions(N, SYNDROME, 32), 2)
    assert other_binom == _live()[0]  # symmetry holds
    assert other_exp != _live()[1], "expected-solutions arm is not reading live code"


def test_control_the_pre_fix_pow_spec_blob_carries_the_off_exponent():
    pre = _blob(PRE_FIX_POW_SPEC_BLOB)
    got = _pow_spec_exponents(pre)
    assert got == (238.6, 17.0), "pre-fix blob states %s, expected (238.6, 17.0)" % (got,)
    # the defect is present by value: its own subtraction does not hold
    assert round(got[0] - 256, 2) != -got[1]


def test_control_the_pre_fix_decoupled_blob_states_2_to_the_minus_17():
    pre = _blob(PRE_FIX_DECOUPLED_BLOB)
    got = _decoupled_exponent(pre)
    assert got == 17.0, "pre-fix decoupled blob states 2^-%s, expected 2^-17" % (got,)


def test_control_a_perturbed_digit_is_caught():
    t = POW_SPEC.read_text(encoding="utf-8")
    gx, gy = _pow_spec_exponents(t)
    mutated = t.replace("2^{238.55 ", "2^{238.65 ", 1)
    assert mutated != t, "mutation could not alter the exponent"
    assert _pow_spec_exponents(mutated) != (gx, gy), "reader did not see the mutation"
