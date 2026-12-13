"""THE MINER-COST FACTOR WAS WRONG IN BOTH DOCS, IN OPPOSITE DIRECTIONS.

THE DEFECT, MEASURED 2026-12-13 at cf58a18
-----------------------------------------
`docs/MQ_POW_SPEC_DRAFT.md` stated, immediately after printing its own measured
histogram:

    So the expected number of SOLVES per accepted share is `1/(1-p0) ~= 1.59`,
    not 1.

and `docs/MQ_POW_COMPARISON.md` stated, in the same commit:

    So total honest work per block = solve_cost(n) x 2^t.

Those are 59% apart. One of them had to be wrong, and both were.

WHAT THE PRINTED HISTOGRAM ACTUALLY GIVES. The spec prints
`0:150 1:156 2:69 3:17 4:7 5:1` over 400 nonces. That is 378 solutions total, so
the mean is **0.9450** and p0 = 150/400 = **0.375** exactly.

    formula stated      1/(1-p0) with p0=0.375          = 1.6
    figure printed      1.59
    where 1.59 comes from  rounding p0 to 0.37 first     = 1.5873

So the spec's arithmetic did not match its own stated inputs, and the gap is
large enough that no reading of "~=" covers it: 1.6 vs 1.59 at two decimal places
is a different number, arrived at by rounding the input before the division.

WORSE, THE FORMULA IS THE WRONG ONE. `1/(1-p0)` is the runs-per-share factor only
if a run returns AT MOST ONE solution. The histogram two lines above it says
otherwise: `2:69 3:17 4:7 5:1` is **94 of 400 nonces (23.5%) returning two or
more**, and the miner tests EVERY solution a run returns -- a run yielding two
candidates has already bought two trials. Over runs, the candidates per run is
the MEAN, so:

    runs per accepted share    1/mean = 1/0.9450 = 1.0582   at n=12
                               1/1.0750 = 0.9302            at n=16

The n=16 arm the spec prints in the same sentence has mean 1.0750 -- MORE than
one solution per run -- where 1/(1-p0) would still have returned 1.5385. A
formula that assumes at most one solution returns a factor above 1.5 on an arm
its own sentence says averages more than one.

AND AT 4-SIGMA THE FACTOR IS NOT DISTINGUISHABLE FROM 1. Mean 0.9450 with a
standard error of 0.050 (sqrt(1/400) under the stated distribution) puts the runs
factor at 1.058 +/- 0.056. That is why the honest statement is `2^t` in the table
with the 5.8% bound in a note, rather than folding an unmeasured constant into a
column -- and it is why the spec could not have defended 1.59 even if the formula
had been right.

WHY IT SURVIVED. Nothing read it. `grep -rn "1\\.59" tests/ pqmine/ tools/` at
cf58a18 returned ZERO hits, and test_the_miner_cost_claims_are_measured_not_
asserted.py re-derives the histogram and the p0 band but never touches the
constant DERIVED from them. A measurement with an unchecked arithmetic step
attached is how a right number becomes a wrong one and stays that way.

WHAT IS PINNED HERE: the arithmetic -- the stated factor must be 1/mean of the
stated histogram, to 4 decimal places -- and agreement between the two docs, so
neither can drift back. The MEASUREMENT of the histogram is pinned by the
neighbouring file and is not re-run here.
"""
from __future__ import annotations

import re
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "docs/MQ_POW_SPEC_DRAFT.md"
CMP_REL = "docs/MQ_POW_COMPARISON.md"

#: The spec blob this pin was written against. NAMED, never `HEAD:` -- a control
#: that reads HEAD becomes a test of the fixed tree the moment it lands. Same
#: reasoning as the manifest pin at 87632012 and the census pin at 0b42ed1b.
PRE_FIX_BLOB = "f18ff8d81ba1a836ad0d25c3880218e11e62d6af"

#: The pre-fix claim, verbatim, as a reader would quote it.
PRE_FIX_CLAIM = "1/(1-p0) \u2248 1.59"

#: The printed histogram, as the doc spells it. Parsed rather than hard-coded, so
#: editing the histogram moves the derived factor instead of silently leaving a
#: stale number beside a changed population.
HIST_RE = re.compile(r"`0:(\d+) 1:(\d+) 2:(\d+) 3:(\d+) 4:(\d+) 5:(\d+)`")


def _read(rel: str, root: Path | None = None) -> str:
    base = root or REPO_ROOT
    raw = (base / rel).read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n")


def _blob(sha: str) -> str:
    out = subprocess.run(
        ["git", "cat-file", "blob", sha],
        cwd=str(REPO_ROOT), capture_output=True, check=True,
    ).stdout
    return out.decode("utf-8").replace("\r\n", "\n")


def histogram(text: str) -> list[int]:
    """The printed solution histogram, as counts indexed by solution count."""
    match = HIST_RE.search(text)
    assert match is not None, (
        "the spec no longer prints its solution histogram in the pinned form, so "
        "the derived factor has no population to move with")
    return [int(g) for g in match.groups()]


def runs_factor(counts: list[int]) -> Fraction:
    """Runs per accepted share, exactly: 1/mean = sum(n) / sum(n*k)."""
    total = sum(counts)
    solutions = sum(k * c for k, c in enumerate(counts))
    assert solutions > 0, "the histogram reports no solutions at all"
    return Fraction(total, solutions)


def states_claim(text: str) -> bool:
    """Is the pre-fix constant stated as this document's own conclusion?"""
    return PRE_FIX_CLAIM in text


class TheFactorIsTheMeanOfTheStatedHistogram(unittest.TestCase):
    """Arm 1-3: the arithmetic, re-derived, on the live documents."""

    def setUp(self):
        self.spec = _read(SPEC_REL)
        self.cmpd = _read(CMP_REL)

    def test_the_histogram_yields_the_factor_the_spec_states(self):
        """Arm 1: stated factor == 1/mean of the stated histogram, to 4 dp."""
        counts = histogram(self.spec)
        factor = runs_factor(counts)
        want = round(float(factor), 4)
        self.assertIn(
            "%.4f" % want, self.spec,
            "the spec prints a histogram whose runs-per-share factor is %.4f "
            "(mean %.4f over %d nonces) but does not state that number. A factor "
            "beside a histogram is either derived from it or it is a second, "
            "unsourced claim." % (want, float(Fraction(sum(k * c for k, c in
                                                      enumerate(counts)), sum(counts))),
                                  sum(counts)))

    def test_the_fraction_the_formula_needs_is_stated(self):
        """Arm 2: 23.5% of nonces return two or more, and the doc must say so.

        This is the fact that makes 1/(1-p0) the wrong formula -- without it a
        later editor has no reason not to restore the shortcut.
        """
        counts = histogram(self.spec)
        multi = sum(counts[2:])
        total = sum(counts)
        pct = 100.0 * multi / total
        self.assertAlmostEqual(pct, 23.5, places=1)
        self.assertIn(
            "23.5%", self.spec,
            "%d of %d nonces (%.1f%%) return two or more solutions, which is why "
            "runs-per-share is 1/mean and not 1/(1-p0); the spec must state it or "
            "the formula's justification is invisible" % (multi, total, pct))
        self.assertIn(
            "1/mean", self.spec,
            "the spec does not state the factor as 1/mean, so a reader cannot "
            "see that it is the mean and not the zero-fraction that sets it")

    def test_both_documents_state_the_same_factor(self):
        """Arm 3: the comparison table and the spec cannot disagree by 59%."""
        counts = histogram(self.spec)
        want = "%.4f" % round(float(runs_factor(counts)), 4)
        self.assertIn(want, self.cmpd,
                      "the comparison doc's per-block note does not state %s, so "
                      "the two documents can drift apart again" % want)
        # and the comparison doc must say the factor is a MEASUREMENT with a
        # bound, not an exact multiplier folded silently into the table
        self.assertIn(
            "+/-", self.cmpd,
            "the comparison doc states the factor without a sampling bound, so "
            "a 5.8%% effect with a 5.6%% standard error reads as exact")


class ThePreFixBlobCarriesTheDefect(unittest.TestCase):
    """Arm 4-5: by-value controls. A predicate that cannot reject is dead code."""

    def setUp(self):
        self.pre = _blob(PRE_FIX_BLOB)

    def test_control_pre_fix_blob_does_state_the_claim(self):
        self.assertTrue(
            states_claim(self.pre),
            "the pre-fix blob does not carry the claim, so arm 5 was never "
            "exercised and this pin is not aimed at a real defect")

    def test_control_pre_fix_blob_fails_the_live_predicate(self):
        """Arm 5: the live doc passes, the pre-fix doc fails the SAME predicate."""
        self.assertFalse(
            states_claim(_read(SPEC_REL)),
            "the current spec still states 1/(1-p0) as its own conclusion")
        self.assertTrue(
            states_claim(self.pre),
            "the predicate cannot distinguish the two trees, so it is vacuous")

    def test_control_pre_fix_arithmetic_did_not_match_its_own_inputs(self):
        """Arm 6: the pre-fix figure was wrong BY ARITHMETIC, not just by method.

        p0 = 150/400 = 0.375 exactly, and 1/(1-p0) = 1.6. The blob printed 1.59.
        This arm proves that independently of the formula question, so the defect
        does not rest on my reading of which formula was intended.
        """
        counts = histogram(self.pre)
        p0 = Fraction(counts[0], sum(counts))
        self.assertEqual(p0, Fraction(3, 8))
        self.assertEqual(Fraction(1, 1) / (1 - p0), Fraction(8, 5))
        # The blob states the fraction as a PERCENTAGE (37.50%), not as 0.375.
        # My first version of this arm asserted the decimal form and went red on
        # a document that had not changed -- the arm was wrong, not the doc.
        self.assertIn("37.50%", self.pre,
                      "the pre-fix blob no longer states 37.50%, so this arm is "
                      "testing a document that changed under it")
        self.assertIn(
            "1.59", self.pre,
            "the pre-fix blob does not state the figure this arm corrects")


class TheCorrectionStatesItsOwnBound(unittest.TestCase):
    """Arm 7: the honest statement at this sample size is a bound, not a point."""

    def test_the_bound_is_the_standard_error(self):
        spec = _read(SPEC_REL)
        counts = histogram(spec)
        total = sum(counts)
        # The bound comes from the PRINTED HISTOGRAM's own SAMPLE variance, which
        # is the only variance this document has. My first version assumed a
        # Poisson variance and computed 0.054 by coincidence while naming the
        # wrong method -- measured variance 0.914 sits near the mean 0.945, so
        # the two answers nearly agree. Deriving it the stated way is the point.
        mean = Fraction(sum(k * c for k, c in enumerate(counts)), total)
        svar = Fraction(
            sum(c * (Fraction(k) - mean) ** 2 for k, c in enumerate(counts)),
            total - 1)
        se_mean = (float(svar) / total) ** 0.5
        factor = 1.0 / float(mean)
        bound = factor * se_mean / float(mean)  # d(1/m)/dm * se
        self.assertIn(
            "%.3f" % float(svar), _read(CMP_REL),
            "the comparison doc must state the sample variance it used (%.3f); a "
            "bound with no stated variance is a quoted number wearing a "
            "derivation" % float(svar))
        stated = "+/- %.3f" % round(bound, 3)
        self.assertIn(
            stated, _read(CMP_REL),
            "the comparison doc should state the bound %s for its factor; a "
            "point estimate with a standard error this large is the same defect "
            "one level up" % stated)


if __name__ == "__main__":
    unittest.main()
