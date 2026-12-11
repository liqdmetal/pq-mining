"""The satisfiability cap had two implementations and they disagreed.

THE DISCREPANCY THESE ARMS PREVENT
----------------------------------
docs/POW_SPEC.md section 5 named `pqmine/calibration.py` for difficulty and
published one number:

    Satisfiability cap: t_cap = max t with >= 2^4 expected solutions
      -> t_cap = 165 at w_max=32, log2(E) = 4.0086 (bounded-language cap)

Two functions claim to compute that number. Measured 2026-12-12:

    calibration.max_matched_bits(512, 256, 32, 4.0)        = 164
    bounded_work.max_matched_bits_bounded(512, 256, 32, 4) = 165

One retarget step apart, and the gap is not rounding. The verifier accepts
every support weight from 1 through w_max (POW_SPEC section 4 rule 2), so the
population of accepted supports is the SUM

    log2 sum_{w=1..32} C(512, w) = 169.008627

while `calibration.max_matched_bits` divided the SINGLE term

    log2 C(512, 32)              = 168.909548

a difference of exactly 0.099079 bits. That is smaller than one retarget step,
so it only shows up as a cap that is off by one -- which is precisely how it
stayed invisible: 169.008627 - 4 = 165.008627 floors to 165, and
168.909548 - 4 = 164.909548 floors to 164.

WHY IT MATTERS AND WHICH WAY. The consequence was measured, not argued:

    ChainParams(pow=PoWParams(matched_bits=165))  -> ACCEPTED by testnet,
    because testnet gates retargets on
    bounded_work.max_matched_bits_bounded, which says 165.

So a chain could legally START at 165 while `calibration.py` -- the module the
spec names -- reported the cap as 164, and `calibration.difficulty_ladder`
returned 165 rungs topping out at 164. A miner calibrating from the named module
would refuse the hardest legal rung, and an operator reading `Calibration.summary`
would be told an instance at 165 is over budget when the gate permits it.

The direction is the unflattering one for the spec's own claim: the published
165 was the LOOSER number, and the named module was the stricter one, so nothing
here makes the design look better than it is -- but two implementations of one
published number cannot both be right, and a consensus-adjacent cap is not a
place to leave the reader to pick.

THE FIX, and why this direction. `calibration` now computes the bounded-language
volume its own verifier accepts, which is what the spec publishes, what
`bounded_work` already computed, and what `testnet` enforces. `log2_solutions`
on `Calibration` switched with it: it was the exact-weight term, so a
satisfiability figure was being quoted for a language the verifier does not
implement. Both now state their basis on the record -- `Calibration.summary`
carries `satisfiability_basis` and keeps the exact-weight figure beside it under
its own name, so the two can be compared rather than confused.

NOT CHANGED, DELIBERATELY. `log2_expected_solutions` still computes the very
exact-weight quantity, because its docstring already says so and test_calibration
pins it for paper comparison. The defect was never that the exact-weight figure
existed; it was that it was silently used as the answer.

A guard with no failing control may be vacuous, so every arm here has one: the
last two read the PRE-FIX blob by sha with `git cat-file blob` and execute it, so
they fail if the defect is reintroduced AND fail if this file ever stops reading
the real pre-fix source.
"""
import math
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pqmine import bounded_work, calibration  # noqa: E402
from pqmine.verifier import PoWParams  # noqa: E402

# The pre-fix blob of pqmine/calibration.py, pinned as a full sha and read with
# `git cat-file blob` so the control executes the source that shipped.
PRE_FIX_CALIBRATION = "1ced7dd792289020e622645f8844b5a42ec2b1f1"

# The shipped profile, and the zero-surplus volume that makes the gap exact.
N, K, W = 512, 256, 32
SURPLUS = 4.0
LOG2_BOUNDED_VOLUME = 169.008627  # log2 sum_{w=1..32} C(512,w)
LOG2_EXACT_TERM = 168.909548      # log2 C(512,32)


def _pre_fix_source():
    """Read the pre-fix calibration.py out of git, or fail loudly.

    A control that silently skips is not a control, so this raises rather than
    skipping when the blob cannot be read.
    """
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "cat-file", "blob", PRE_FIX_CALIBRATION],
            capture_output=True, text=True, check=True, timeout=120,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError,
            subprocess.TimeoutExpired) as exc:
        pytest.fail("could not read pre-fix blob %s: %s" % (PRE_FIX_CALIBRATION, exc))


# ---------------------------------------------------------------- the defect


def test_the_two_implementations_publish_the_same_cap():
    """One published number, two implementations: they must agree by value."""
    ours = calibration.max_matched_bits(N, K, W, SURPLUS)
    theirs = bounded_work.max_matched_bits_bounded(N, 256, W, SURPLUS)
    assert ours == theirs, (
        "calibration says %d and bounded_work says %d; POW_SPEC section 5 "
        "publishes 165 and testnet gates retargets on the bounded figure, so "
        "the named module must compute the same population" % (ours, theirs)
    )


def test_the_cap_is_the_published_165():
    """The spec's own worked example, asserted by value."""
    assert calibration.max_matched_bits(N, K, W, SURPLUS) == 165, (
        "POW_SPEC section 5 publishes t_cap = 165 at w_max=32 with "
        "log2(E) = 4.0086; the whole point of the section is that this number "
        "is re-derivable"
    )


def test_the_difference_is_the_bounded_volume_not_rounding():
    """Name the 0.099079 bits, so the arm cannot pass for the wrong reason."""
    bounded = calibration.log2_expected_bounded_solutions(N, K, W, 0)
    exact = calibration.log2_expected_solutions(N, K, W, 0)
    assert abs(bounded - LOG2_BOUNDED_VOLUME) < 1e-6
    assert abs(exact - LOG2_EXACT_TERM) < 1e-6
    gap = bounded - exact
    assert abs(gap - 0.099079) < 1e-5, (
        "the two volumes differ by log2(sum w<=32)/C(512,32), which is "
        "0.099079 bits -- if this moved, the population changed, not the cap"
    )
    # And the gap is what flips the floor, not the surplus.
    assert math.floor(bounded - SURPLUS) == 165
    assert math.floor(exact - SURPLUS) == 164


def test_the_ladder_reaches_the_cap_it_advertises():
    """A ladder that stops one rung short of its own cap is the same defect."""
    ladder = calibration.difficulty_ladder(N, K, W, SURPLUS)
    assert ladder[-1].matched_bits == 165, (
        "the ladder tops out at %d rungs short of the cap it reports"
        % (165 - ladder[-1].matched_bits)
    )
    assert ladder[-1].log2_solutions >= SURPLUS - 1e-9, (
        "the top rung must still clear the surplus it was built to clear"
    )


def test_the_verifier_language_is_the_one_the_cap_counts():
    """Bounded, not exact: the cap must be satisfiable at every accepted weight."""
    top = calibration.difficulty_ladder(N, K, W, SURPLUS)[-1]
    # The verifier accepts 1..w_max, so the top rung's satisfiability is the
    # bounded sum. Counting only weight 32 would understate it by 0.0991 bits.
    bounded = calibration.log2_expected_bounded_solutions(
        N, K, top.w, top.matched_bits,
    )
    exact = calibration.log2_expected_solutions(N, K, top.w, top.matched_bits)
    assert bounded >= SURPLUS - 1e-9
    assert exact < SURPLUS, "the exact term no longer explains the old cap"
    assert top.log2_solutions == pytest.approx(bounded), (
        "Calibration.log2_solutions must report the language the verifier "
        "accepts, not the w-exact term"
    )


def test_the_summary_states_its_satisfiability_basis():
    """An unstated basis reads as the exact-weight term; name it and keep both."""
    summary = calibration.Calibration(N, K, W, 165, SURPLUS).summary()
    assert "satisfiability_basis" in summary, (
        "a satisfiability figure whose basis is unstated is the defect this "
        "file exists for"
    )
    assert "1..32" in summary["satisfiability_basis"], (
        "the basis must name the weight range, not just say 'bounded'"
    )
    assert summary["log2_expected_solutions"] == pytest.approx(4.01, abs=0.01)
    assert summary["log2_expected_solutions_exact_weight"] == pytest.approx(
        3.91, abs=0.01,
    ), "the exact-weight figure must stay published under its own name"


def test_a_legal_start_is_not_above_the_reported_cap():
    """The measured consequence: testnet accepts 165, so 164 cannot be the cap."""
    from pqmine.testnet import ChainParams
    # If construction rejects a 165-profile this arm is testing nothing, so
    # assert the premise before drawing the conclusion.
    params = ChainParams(pow=PoWParams(matched_bits=165))
    assert params.pow.matched_bits == 165, "the premise moved: 165 is not a legal start"
    assert calibration.max_matched_bits(N, K, W, SURPLUS) >= 165, (
        "testnet admits a chain starting at 165 while calibration reports the "
        "cap as %d" % calibration.max_matched_bits(N, K, W, SURPLUS)
    )


# ------------------------------------------------- by-value controls on the blob


def test_control_the_pre_fix_blob_really_computed_164():
    """Execute the pre-fix function: it must produce the wrong number."""
    src = _pre_fix_source()
    assert "log2_binom(n, w) - surplus_bits" in src, (
        "the pre-fix cap must be the exact-weight expression, or this control "
        "is testing a different defect"
    )
    ns = {
        "math": math,
        # The real helper, so the control exercises the real arithmetic rather
        # than a stub that could agree with anything.
        "log2_binom": calibration.log2_binom,
    }
    start = src.index("def max_matched_bits(")
    end = src.index("\ndef ", start + 5)
    exec(compile(src[start:end], "<pre-fix max_matched_bits>", "exec"), ns)
    assert ns["max_matched_bits"](N, K, W, SURPLUS) == 164, (
        "the pre-fix blob must return 164 for this control to be about the "
        "defect at all"
    )
    assert calibration.max_matched_bits(N, K, W, SURPLUS) == 165, (
        "and the shipped function must no longer agree with it"
    )


def test_control_the_pre_fix_blob_had_no_basis_field():
    """The second half of the fix: the record never said what it counted."""
    src = _pre_fix_source()
    assert "satisfiability_basis" not in src, (
        "the pre-fix blob must lack the basis field, or the arm above is not "
        "the change it claims to be"
    )
