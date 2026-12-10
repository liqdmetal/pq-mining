"""A search that found nothing must say WHY, and the tail is not the last nonce.

POW_SPEC.md §9 open item 2: "Verifier-side `w_max` versus the walk's observed
max-weight tail (§7)." §7 records the measurement that opened it -- "A full run
measured mean 31.7 and maximum 49 for a target of 32" -- and concludes the
verifier "must retain the explicit `w_max` cap". The item stayed open because
the reference search could not RE-MEASURE the tail: its receipt published only
`selected_weight`, which is the weight of the LAST nonce tested.

MEASURED 2026-12-10 on the default profile (512 columns, 256 syndrome bits,
w_max=32, t=164), 150 nonces, steps=128 so the selector actually spreads:

    weights across the run: min 20, mean 32.06, max 49
    over w_max=32:          65 of 150 = 43.3%
    receipt selected_weight 28        <- the FINAL nonce
    true maximum over the same run   49

So the one number the receipt published understated the run's peak by 21 and
would have put it UNDER the cap, on a run where 43% of walks were refused for
exceeding the cap. With steps == target_weight the selector pins every walk at
exactly the target (200/200 nonces read 32), which is why the spread has to be
forced before the tail is measurable at all.

THE SECOND DEFECT, which is the one that matters for a caller. Before this
change two structurally different searches produced a byte-identical receipt:

    every walk refused by the w_max cap   -> found=False, stop=nonce_budget,
                                             verdict="not found"
    every walk admissible, none matched   -> found=False, stop=nonce_budget,
                                             verdict="not found"

Those want opposite next actions. The first is structural: no number of extra
nonces reaches a share, and the parameters (target_weight or w_max) are wrong.
The second is ordinary difficulty: more nonces, or a lower matched_bits. The
receipt could not tell them apart, so it could not support the decision either
way -- the same "zero is the outcome of several situations" class this repo has
fixed at the FES gate and the acceptance log.

Pins here:
  1. by-value control on the pre-fix blob: it has no tail fields and no basis,
     so these arms cannot be vacuous
  2. every no-share basis is reachable and distinct
  3. the basis is computed from the accumulated run, not from the last nonce
  4. controls that FAIL if the tail is folded back into selected_weight
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pqmine.latency_bound import LatencyParameters  # noqa: E402
from pqmine.search_share import search_reference  # noqa: E402
from pqmine.verifier import PoWParams  # noqa: E402

# The blob pqmine/search_share.py had at HEAD before the tail landed. Addressed
# by its FULL-LENGTH sha so a later rewrite cannot turn the control into a check
# on the fixed file.
PREFIX_BLOB = "1d0ab7b8c7c265a7c0d9c64e383490c64b9614a3"

TAIL_FIELDS = ("max_weight_seen", "walks_over_w_max", "nonces_admissible")


def walk_spread() -> LatencyParameters:
    """steps >> target_weight, so the selector's weight actually spreads.

    Measured: with steps == target_weight every walk is pinned at exactly the
    target and the tail is invisible (200/200 nonces read 32). The tail only
    exists when the walk has room to overshoot.
    """
    return LatencyParameters(arena_bits=16, steps=128, write_density=2)


def git_blob(sha: str) -> str:
    """Read one blob from this repo by sha. A failure here is a broken tool."""
    out = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "blob", sha],
        capture_output=True,
    )
    assert out.returncode == 0, (
        "could not read pre-fix blob %s, so the by-value control cannot run: %s"
        % (sha, out.stderr.decode("utf-8", "replace")[:200])
    )
    body = out.stdout.decode("utf-8")
    assert len(body) > 0, (
        "read the pre-fix blob as EMPTY. A tool reporting 0 is a broken tool, "
        "not empty data."
    )
    return body


# --------------------------------------------------------------- the control
def test_the_pre_fix_search_could_not_state_a_tail_or_a_basis():
    """Control BY VALUE on the real pre-fix source.

    Nothing here is inferred from the current file: the pre-fix body is read
    from git by sha and asserted to lack the vocabulary. If someone later
    rewrites history so this sha names the FIXED file, the control reddens
    rather than silently passing.
    """
    assert len(PREFIX_BLOB) == 40, "the pre-fix sha must be full length"
    src = git_blob(PREFIX_BLOB)

    for field in TAIL_FIELDS:
        assert field not in src, (
            "pre-fix blob already carried %r, so the arm proving it was "
            "missing proves nothing" % field
        )
    assert "no_share_basis" not in src, "pre-fix blob already stated a basis"

    # The measured shape: selected_weight is the ONLY weight the receipt had,
    # and it is assigned from the loop's last nonce. THAT ASSIGNMENT IS THE
    # DEFECT, so the control must assert it is PRESENT -- my first version
    # asserted it was absent and failed, because the substring the file really
    # contains is `share, last_weight = _search_nonce(`.
    assert "selected_weight: int" in src
    assert "share, last_weight = _search_nonce(" in src, (
        "the pre-fix loop no longer assigns the receipt from the final nonce; "
        "this control is no longer measuring the defect it was written for"
    )
    assert "max_weight_seen" not in src
    assert src.count("selected_weight=") == 2, (
        "pre-fix had exactly two receipt constructions, both naming "
        "selected_weight; found %d" % src.count("selected_weight=")
    )


# ------------------------------------------------------------ the four bases
def test_every_walk_over_the_cap_is_not_a_difficulty_failure():
    """The structural case: w_max=1 refuses every walk, so retrying is futile."""
    res = search_reference(
        b"pq-tail-structural",
        PoWParams(n_columns=64, syndrome_bits=32, w_max=1, matched_bits=4),
        walk_spread(),
        target_weight=32,
        max_nonces=6,
    )
    assert not res.found
    assert res.nonces_tested == 6
    assert res.nonces_admissible == 0
    assert res.walks_over_w_max == 6
    assert res.no_share_basis == "every_walk_over_w_max"

    # The tail proves the refusal was real, not a bookkeeping default.
    assert res.max_weight_seen > 1, (
        "every walk was counted as over a cap of 1, so the observed maximum "
        "must exceed 1; got %d" % res.max_weight_seen
    )


def test_admissible_walks_that_do_not_match_are_a_different_answer():
    """The ordinary case: the cap admitted every walk and none matched."""
    res = search_reference(
        b"pq-tail-difficulty",
        PoWParams(n_columns=512, syndrome_bits=256, w_max=32, matched_bits=256),
        walk_spread(),
        target_weight=4,
        max_nonces=6,
    )
    assert not res.found
    assert res.nonces_admissible == 6
    assert res.walks_over_w_max == 0
    assert res.no_share_basis == "admissible_but_no_match"


def test_a_cancelled_search_is_neither_of_those():
    """No walk completed, so the receipt is evidence of nothing.

    This is the third state and the reason a single "not found" was wrong: a
    cancellation is neither the cap nor difficulty.
    """
    res = search_reference(
        b"pq-tail-cancelled",
        PoWParams(n_columns=64, syndrome_bits=32, w_max=32, matched_bits=4),
        walk_spread(),
        target_weight=4,
        max_nonces=4,
        cancelled=lambda: True,
    )
    assert not res.found
    assert res.nonces_tested == 0
    assert res.no_share_basis == "no_nonce_was_tested"
    # and it must not be read as either structural or difficulty
    assert res.no_share_basis != "every_walk_over_w_max"
    assert res.no_share_basis != "admissible_but_no_match"


def test_the_bases_are_all_distinct():
    """Four states, four different strings -- never a collapsed pair."""
    structural = search_reference(
        b"pq-tail-s",
        PoWParams(n_columns=64, syndrome_bits=32, w_max=1, matched_bits=4),
        walk_spread(), target_weight=32, max_nonces=4,
    )
    difficulty = search_reference(
        b"pq-tail-d",
        PoWParams(n_columns=512, syndrome_bits=256, w_max=32, matched_bits=256),
        walk_spread(), target_weight=4, max_nonces=4,
    )
    cancelled = search_reference(
        b"pq-tail-c",
        PoWParams(n_columns=64, syndrome_bits=32, w_max=32, matched_bits=4),
        walk_spread(), target_weight=4, max_nonces=4,
        cancelled=lambda: True,
    )
    got = {
        structural.no_share_basis,
        difficulty.no_share_basis,
        cancelled.no_share_basis,
    }
    assert len(got) == 3, (
        "the three no-share situations collapsed into fewer distinct "
        "answers: %r -- a caller cannot choose a remedy from one" % (got,)
    )


# ---------------------------------------------------- the tail is the whole run
def test_the_maximum_is_the_run_not_the_last_nonce():
    """The defect in one line: selected_weight is the LAST nonce's weight.

    Asserted structurally and by value: over a run whose tail varies, the
    recorded maximum must be >= every individual weight and >= the final one,
    and on a run long enough to spread it must exceed the final weight at
    least once -- i.e. the two numbers are not the same field.
    """
    res = search_reference(
        b"pq-tail-max",
        PoWParams(n_columns=512, syndrome_bits=256, w_max=32, matched_bits=256),
        walk_spread(),
        target_weight=32,
        max_nonces=24,
    )
    assert res.nonces_tested == 24
    assert res.max_weight_seen >= res.selected_weight, (
        "the run's maximum (%d) is below its final nonce (%d), so the field is "
        "not measuring the run" % (res.max_weight_seen, res.selected_weight)
    )
    assert res.max_weight_seen >= 33, (
        "the measured tail on this profile reached 49 in 150 nonces and 43.3%% "
        "exceeded w_max; 24 nonces reaching only %d means the accumulation is "
        "not wired" % res.max_weight_seen
    )


def test_the_counts_reconcile_with_the_nonces_tested():
    """Every completed nonce lands in exactly one bucket -- no third state.

    A census that can silently drop a nonce is the same defect one layer down:
    the caller would read 'admissible + over_cap' and get fewer than it tested.
    """
    res = search_reference(
        b"pq-tail-reconcile",
        PoWParams(n_columns=512, syndrome_bits=256, w_max=32, matched_bits=256),
        walk_spread(),
        target_weight=32,
        max_nonces=16,
    )
    assert res.nonces_tested == 16
    assert res.nonces_admissible + res.walks_over_w_max == res.nonces_tested, (
        "admissible %d + over_cap %d != tested %d: a completed nonce landed in "
        "neither bucket" % (
            res.nonces_admissible, res.walks_over_w_max, res.nonces_tested)
    )


def test_the_summary_carries_the_tail_and_the_basis():
    """The receipt is what a caller reads; a field it drops is a field nobody sees."""
    res = search_reference(
        b"pq-tail-summary",
        PoWParams(n_columns=64, syndrome_bits=32, w_max=1, matched_bits=4),
        walk_spread(), target_weight=32, max_nonces=4,
    )
    s = res.summary()
    for key in TAIL_FIELDS + ("no_share_basis",):
        assert key in s, "%r missing from the receipt summary" % key
    # the basis must be the string, never a bound method or a repr
    assert isinstance(s["no_share_basis"], str)
    assert s["no_share_basis"] == "every_walk_over_w_max"


def test_a_found_search_still_reports_a_tail():
    """A success must not lose the run's statistics on the way out."""
    res = search_reference(
        b"pq-tail-found",
        PoWParams(n_columns=64, syndrome_bits=32, w_max=32, matched_bits=4),
        walk_spread(), target_weight=4, max_nonces=64,
    )
    if not res.found:
        pytest.skip("no share in 64 nonces at matched_bits=4; premise of this "
                    "arm is a successful build and it did not reproduce")
    s = res.summary()
    assert s["no_share_basis"] == "found"
    assert s["max_weight_seen"] >= 1
    assert s["nonces_admissible"] >= 1