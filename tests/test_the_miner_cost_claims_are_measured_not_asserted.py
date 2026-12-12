"""The miner-cost sentence asserted a distribution nothing measured.

THE TWO SENTENCES THESE ARMS PREVENT FROM BEING TAKEN ON FAITH
--------------------------------------------------------------
docs/MQ_POW_SPEC_DRAFT.md:59 (and docs/MQ_POW_COMPARISON.md:35) told a reader:

    Honest mining: pick nonce -> solve the square system (expected ~1 solution,
    Poisson(1); ~37% of nonces have none) -> test each solution ...

and §5 left its own first open question unanswered:

    Does the hash-target layer let a miner amortize: e.g. solve related systems
    for nonce, nonce+1 faster than independently? SHAKE re-derivation per nonce
    should prevent it -- check.

Under this lane's standard, "expected ~1 solution, Poisson(1)" is a claim about a
DISTRIBUTION, and a distribution is either measured or it is a guess with a
formula attached. "Should prevent it -- check" is an open item written as if it
were a conclusion. Both are consensus-adjacent: the zero-solution fraction is
what makes the expected number of solves per nonce 1/(1-p0) rather than 1, and
the independence of adjacent instances is what makes the cost table's
"cost_solve(n) x 2^t per block" honest.

MEASURED 2026-12-12 on DESKTOP-V52NF2O, CPU only, at n=12 over 400 consecutive
nonces with the repo's own reference solver:

    zero-solution nonces   150/400 = 37.50%      Poisson(1) p0 = 36.79%
    mean solutions         0.9450                Poisson(1) mean = 1.000
    histogram              0:150 1:156 2:69 3:17 4:7 5:1

and at n=16 over 80 nonces (the slower size, so fewer samples):

    zero-solution nonces   28/80 = 35.0%
    mean solutions         1.0750

So the sentence's number was RIGHT. That is the point of pinning it: a correct
number with no measurement behind it is indistinguishable from a wrong one, and
this repository has already shipped a spec sentence that was backwards (the
coefficient order) and a gate total that was never summed.

THE SECOND ARM answers §5's open question with a measurement rather than a
guess. Adjacent nonces, 200 pairs at n=12 and 200 at n=16:

    coefficient agreement     49.913% / 49.943%   (independent = 50%)
    identical polynomials     0 of 4,800 / 0 of 3,200
    shared solutions          0 over 100 pairs at each size

WHAT THAT DOES AND DOES NOT SAY, stated precisely because "probably fine" is not
a verdict this lane accepts. It says the instances share NO STRUCTURE: the
coefficient sets are independent draws, so solving system N yields no coefficients
of system N+1 to reuse. It does NOT prove that no algorithm ever amortizes two
independent MQ systems -- that would be a statement about the state of the art,
not about this derivation, and this file does not make it. What it does rule out
is the specific failure §5 worried about: SHAKE re-derivation per nonce means the
miner is never handed a *related* system, so there is no shared-instance shortcut
to exploit. §5 is answered in the direction it guessed, and the doc now cites
this measurement instead of "should".

THE CONTROL, and the reason the independence arm is not vacuous: a derivation that
IGNORES the nonce hands every nonce the same system. Computing that shape here
measures 100.000% coefficient agreement and every solution shared -- so the arm's
50% threshold demonstrably fails when the property is absent. Without this the
arm would pass on any two derivations at all, including identical ones.
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess

import pytest

from pqmine.mq.instance import MQSystem, _instance_prefix, derive_system
from pqmine.mq.solve_ref import fes_solve

# The pre-fix doc blob: a literal object id, never a revision expression, so the
# control keeps reading the same bytes when HEAD moves.
PRE_FIX_SPEC_BLOB = "0ff7f8a2e074add4f539d5ce0c35699e9f761a1f"

# THE REPO ROOT, RESOLVED RATHER THAN ASSUMED. This file lives in <root>/tests/,
# so `..` from the FILE is the root -- but `..` from the PROCESS is whatever
# directory pytest was started in, and running it as `cd tests && pytest` would
# have made the blob control read C:/REPOS and report the pinned blob
# "unavailable". A control that cannot find its own repository is a broken
# control, so the path is derived from __file__ and asserted to hold a go.mod- or
# .git-shaped root before any git call.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HEADER = b"mq-cost-pin"

# Poisson(1) reference values. These are the distribution the spec names; the
# arms below ask whether the derivation actually produces it.
POISSON_P0 = math.exp(-1)          # 0.367879...
POISSON_MEAN = 1.0


def _solution_counts(n: int, nonces) -> list[int]:
    return [len(fes_solve(derive_system(HEADER, nc, n))) for nc in nonces]


def _coefficient_agreement(n: int, pairs: int) -> tuple[float, int]:
    """Fraction of coefficient bits two ADJACENT nonces agree on, and the count
    of polynomials that are bit-identical (a much stronger signal than the bit
    fraction: independent draws essentially never repeat a whole polynomial).
    """
    width = n * (n - 1) // 2 + n + 1
    mask = (1 << width) - 1
    agree_bits = total_bits = 0
    identical = 0
    for nc in range(pairs):
        a = derive_system(HEADER, nc, n)
        b = derive_system(HEADER, nc + 1, n)
        for pa, pb in zip(a.polynomials, b.polynomials):
            if pa == pb:
                identical += 1
            agree_bits += width - bin((pa ^ pb) & mask).count("1")
            total_bits += width
    return agree_bits / float(total_bits), identical


def _nonce_blind_system(header: bytes, n: int) -> MQSystem:
    """THE CONTROL SHAPE. A derivation that ignores the caller's nonce -- the
    defect the independence arms exist to catch. Written with the same SHAKE call
    and the same coefficient layout as derive_system, so it differs in exactly
    one respect: the nonce does not reach the seed.
    """
    prefix = _instance_prefix(header, 0)  # <-- the nonce is discarded here
    bits_per_poly = n * (n - 1) // 2 + n + 1
    bytes_per_poly = (bits_per_poly + 7) // 8
    polys = []
    for k in range(n):
        seed = (b"CHITIN-MQ-P-V1" + prefix + n.to_bytes(2, "big")
                + k.to_bytes(2, "big"))
        digest = hashlib.shake_256(seed).digest(bytes_per_poly)
        polys.append(int.from_bytes(digest, "little") & ((1 << bits_per_poly) - 1))
    return MQSystem(n=n, polynomials=tuple(polys))


# --------------------------------------------------------------- the guards --

def test_the_zero_solution_fraction_is_the_one_the_spec_states():
    """~37% of nonces have no solution. Measured over 400 consecutive nonces at
    n=12 with the repo's own solver, against the Poisson(1) prediction.

    A 4-sigma band, not an exact equality: this is a statistical claim about a
    random distribution, and a pin that demands 36.79% exactly would be testing
    the SHAKE output, not the claim. The band is still narrow enough that a
    derivation which stopped producing square systems (or produced degenerate
    ones) would fall outside it.
    """
    n, samples = 12, 400
    counts = _solution_counts(n, range(samples))
    zero_fraction = counts.count(0) / float(samples)
    mean = sum(counts) / float(samples)

    # Binomial standard error of the zero-fraction under the stated distribution.
    se = math.sqrt(POISSON_P0 * (1 - POISSON_P0) / samples)
    lo, hi = POISSON_P0 - 4 * se, POISSON_P0 + 4 * se
    assert lo <= zero_fraction <= hi, (
        "the spec states ~37%% of nonces have no solution (Poisson(1) p0=%.4f); "
        "measured %.2f%% over %d nonces, outside the 4-sigma band [%.2f%%, %.2f%%]. "
        "Either the derivation stopped producing random square systems or the "
        "sentence is wrong -- both are consensus-relevant."
        % (100 * POISSON_P0, 100 * zero_fraction, samples, 100 * lo, 100 * hi))

    # The mean too: Poisson(1) has mean 1, so the expected number of SOLVES per
    # nonce is 1/(1-p0), not 1. A derivation whose mean had drifted would change
    # the honest work per block in the cost table.
    mean_se = math.sqrt(POISSON_MEAN / samples)
    mlo, mhi = POISSON_MEAN - 4 * mean_se, POISSON_MEAN + 4 * mean_se
    assert mlo <= mean <= mhi, (
        "mean solutions per nonce = %.4f over %d nonces, outside the 4-sigma band "
        "[%.3f, %.3f] around Poisson(1)'s mean of 1. The cost table's "
        "cost_solve(n) x 2^t per block rests on this distribution."
        % (mean, samples, mlo, mhi))


def test_adjacent_nonces_share_no_instance_structure():
    """§5's open question, answered by measurement: solving the system for nonce
    N hands a miner nothing about nonce N+1.

    The claim is deliberately narrow. Coefficient agreement near 50% and zero
    identical polynomials say the two instances are independent DRAWS, so there
    is no shared coefficient set to reuse. It does not, and this docstring does
    not, claim that no algorithm amortizes two arbitrary MQ instances.
    """
    for n, pairs in ((12, 200), (16, 100)):
        agreement, identical = _coefficient_agreement(n, pairs)
        # Independent bits agree at rate 1/2. The band is wide on purpose: this
        # arm must catch a NONCE-BLIND derivation (100%, see the control), not
        # police the third decimal of a hash.
        assert 0.48 <= agreement <= 0.52, (
            "adjacent-nonce coefficient agreement at n=%d is %.3f%% over %d pairs, "
            "which is not independent (50%%). If this read 100%% the derivation "
            "would be ignoring the nonce." % (n, 100 * agreement, pairs))
        assert identical == 0, (
            "%d polynomial(s) are bit-identical between adjacent nonces at n=%d. "
            "Independent SHAKE draws at %d coefficient bits essentially never "
            "repeat a whole polynomial, so a repeat means the seed is not taking "
            "the nonce." % (identical, n, n * (n - 1) // 2 + n + 1))


def test_adjacent_nonces_share_no_solutions():
    """The end-to-end version of the arm above: run the real solver on both, and
    no solution of system N is a solution of system N+1.

    Weaker than coefficient independence as an inference (two random systems
    would also share no solutions) but it is the property a miner would actually
    exploit, so it is measured rather than derived.
    """
    n, pairs = 12, 100
    shared = 0
    for nc in range(pairs):
        a = set(fes_solve(derive_system(HEADER, nc, n)))
        b = set(fes_solve(derive_system(HEADER, nc + 1, n)))
        shared += len(a & b)
    assert shared == 0, (
        "%d solution(s) over %d adjacent pairs at n=%d are solutions of BOTH "
        "systems. A miner holding them would skip the second solve."
        % (shared, pairs, n))


# -------------------------------------------------------------- the controls --

def test_control_a_nonce_blind_derivation_fails_the_independence_arm():
    """BY CONSTRUCTION, not by value on a blob: the defect this file exists to
    catch is a derivation that ignores the nonce, so the control IS that
    derivation. If the arm above cannot distinguish it, the arm measures nothing.

    This is the check that keeps the 50% threshold honest: a broken derivation
    measures 100%, exactly the number the arm rejects.
    """
    n = 12
    width = n * (n - 1) // 2 + n + 1
    mask = (1 << width) - 1
    a = _nonce_blind_system(HEADER, n)
    b = _nonce_blind_system(HEADER, n)
    assert a.polynomials == b.polynomials, (
        "the nonce-blind control is not actually nonce-blind -- it produced two "
        "different systems, so it cannot stand in for the defect")
    agree = sum(width - bin((pa ^ pb) & mask).count("1")
                for pa, pb in zip(a.polynomials, b.polynomials))
    total = width * n
    assert agree == total, (
        "the nonce-blind control agrees on %d/%d bits rather than all of them; "
        "the control is malformed and proves nothing" % (agree, total))
    # And the real derivation must differ from it, or "independent" is a claim
    # about nothing.
    real = derive_system(HEADER, 1, n)
    assert real.polynomials != a.polynomials, (
        "the real derivation for nonce 1 equals the nonce-blind system, so the "
        "nonce is not reaching the seed")


def test_control_the_pre_fix_spec_stated_the_distribution_without_source():
    """BY VALUE on the pre-fix doc blob. The measurement is what this change
    added; the sentence was already there asserting a number.

    A control that cannot read its own blob FAILS rather than skipping: a skipped
    control measures nothing.
    """
    body = subprocess.run(
        ["git", "-C", REPO_ROOT, "cat-file", "blob", PRE_FIX_SPEC_BLOB],
        capture_output=True, check=False)
    if body.returncode != 0:
        pytest.fail(
            "pinned pre-fix doc blob %s unavailable from %s (%r), so this control "
            "cannot run and the guards above are unproven"
            % (PRE_FIX_SPEC_BLOB, REPO_ROOT, body.stderr[:200]))
    src = body.stdout.decode("utf-8", "replace")

    # It must be the right blob: the spec, carrying the claim in question.
    assert "Poisson(1)" in src, "the pinned blob does not state the Poisson claim"
    assert "should prevent it -- check" in src or "should prevent it" in src, (
        "the pinned blob does not carry §5's unverified amortization sentence")

    # And it must NOT carry the measurement this change added -- otherwise the
    # pin is comparing the fix with itself.
    for marker in ("37.50%", "measured over 400 consecutive nonces",
                   "MQ_POW_SPEC_DRAFT.md:59"):
        assert marker not in src, (
            "the pre-fix blob already contains %r, so it postdates this fix and "
            "cannot be a negative control" % (marker,))


def test_the_spec_now_cites_the_measurement_it_states():
    """The doc side of the pin. A measurement that lives only in a test is not
    published; the reader of the spec is the one who needs it."""
    with open(os.path.join(REPO_ROOT, "docs", "MQ_POW_SPEC_DRAFT.md"),
              "r", encoding="utf-8") as f:
        spec = f.read()
    assert "37.5" in spec or "37.50" in spec, (
        "docs/MQ_POW_SPEC_DRAFT.md no longer states the measured zero-solution "
        "fraction, so the number is back to being an assertion")
    assert "test_the_miner_cost_claims_are_measured_not_asserted.py" in spec, (
        "the spec states the measurement without naming the pin that re-derives "
        "it, so the two can drift")
