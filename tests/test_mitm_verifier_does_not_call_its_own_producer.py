"""The MITM certificate verifier called its own producer, so nothing was verified.

`verify_mitm_certificate` exists to check one claim: that the reported two-list
construction was MINIMISED over every column split and every accepted support
weight. The old implementation did that by re-running `certify_mitm_attack` and
comparing its result to the certificate, which can only show that the producer is
deterministic. A producer that is merely WRONG certifies itself.

MEASURED at HEAD `88bf6e8` before this change, at the parameters the repo's own
documents use (n=512, syndrome_bits=256, max_weight=32, matched_bits=164):

    true certificate : work_bits 82.446094  split 215  weight 32 (17/15)
    lazy certificate : work_bits 164.000000  split 256  weight 32 (16/16)
    verify(lazy)     -> True

The lazy producer performs NO sweep: it returns a fixed construction whose
claimed work is 1.99x the true minimum. The old verifier accepted it, because it
asked the same function that produced the number whether the number was right.

WHAT THE BROKEN VERIFIER *DID* CATCH, stated so this fix is not oversold: real
edits to a genuine certificate (wrong split, inflated work, wrong weight, short
counts) were already refused, because re-deriving a correct certificate and
comparing catches divergence. The hole was narrower and more serious -- the
producer's own correctness was never in scope, so every certificate the shipped
producer could emit was accepted by construction.

THE FIX recomputes the sweep inside the verifier from `log2_binom` only, and
checks the three things the old version did not: the counts describe a full
sweep, the claimed attack is internally consistent, and its `work_bits` is the
minimum over the recomputed sweep.

HONEST LIMIT: the verifier and the producer still share `log2_binom`. An error
inside that one arithmetic helper moves both. What is no longer shared is the
SEARCH -- its coverage, its cheapness, or its willingness to return a construction
it did not examine. That limit is stated in the docstring rather than hidden.
"""

import dataclasses
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pqmine.bounded_work import (  # noqa: E402
    BoundedWorkError,
    MITMAttack,
    MITMCertificate,
    certify_mitm_attack,
    mitm_attack_work,
    verify_mitm_certificate,
)

# pqmine/bounded_work.py as it stood before this fix, fetched by sha so the
# control keeps reading the same bytes when HEAD moves.
PREFIX_BLOB = "ada059d78c8fe4b33e2ef59c7b40a87b3caecfb8"

# The parameters the repo's own narrative uses. Small enough to sweep, big
# enough that the true minimum is not at a trivial midpoint.
DOC_PARAMS = dict(n=512, syndrome_bits=256, max_weight=32, matched_bits=164)


def _certificate():
    return certify_mitm_attack(**DOC_PARAMS)


def _tampered(**attack_fields):
    cert = _certificate()
    return dataclasses.replace(
        cert, attack=dataclasses.replace(cert.attack, **attack_fields)
    )


def _prefix_verify():
    """Load the PRE-FIX `verify_mitm_certificate` from the blob, by sha."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "cat-file", "blob", PREFIX_BLOB],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        pytest.fail(
            "could not read pre-fix blob %s, so the by-value control cannot run: %s"
            % (PREFIX_BLOB, exc)
        )

    marker = "def verify_mitm_certificate("
    start = out.index(marker)
    end = out.index("\ndef ", start + len(marker))
    body = out[start:end]

    namespace = {"MITMCertificate": MITMCertificate}
    exec(compile(body, "<prefix-verify>", "exec"), namespace)
    return namespace["verify_mitm_certificate"], namespace


# ------------------------------------------------------------------ the guard

def test_the_genuine_certificate_still_verifies():
    """Control: the fix must not break the honest path."""
    assert verify_mitm_certificate(_certificate()) is True


def test_the_certificate_is_the_true_minimum_over_the_whole_sweep():
    """The claim the certificate makes, checked here rather than asserted."""
    cert = _certificate()
    best = math.inf
    for cut in range(1, DOC_PARAMS["n"]):
        attack = mitm_attack_work(
            DOC_PARAMS["n"], DOC_PARAMS["syndrome_bits"],
            DOC_PARAMS["max_weight"], DOC_PARAMS["matched_bits"],
            split_index=cut,
        )
        best = min(best, attack.work_bits)
    assert math.isclose(cert.attack.work_bits, best, abs_tol=1e-9)


def test_a_lazy_producer_no_longer_certifies_itself(monkeypatch):
    """THE DEFECT. A producer that sweeps nothing must not get a True.

    The lazy certificate is internally consistent -- it describes a real
    construction at split 256 -- so only the minimality check can refuse it.
    """
    import pqmine.bounded_work as bw

    def lazy(*_args, **_kwargs):
        return MITMCertificate(
            n=DOC_PARAMS["n"], syndrome_bits=DOC_PARAMS["syndrome_bits"],
            max_weight=DOC_PARAMS["max_weight"],
            matched_bits=DOC_PARAMS["matched_bits"],
            attack=MITMAttack(
                target_weight=32, left_weight=16, right_weight=16,
                left_list_bits=124.0, right_list_bits=124.0,
                matched_bits=DOC_PARAMS["matched_bits"],
                work_bits=164.0, expected_pair_excess_bits=84.0, split_index=256,
            ),
            split_count=DOC_PARAMS["n"] - 1,
            weight_count=DOC_PARAMS["max_weight"],
        )

    monkeypatch.setattr(bw, "certify_mitm_attack", lazy)
    assert verify_mitm_certificate(lazy()) is False


def test_a_certificate_that_lies_about_its_own_work_is_refused():
    """Internally inconsistent, so the consistency check alone refuses it."""
    assert verify_mitm_certificate(_tampered(work_bits=164.0)) is False


def test_a_certificate_that_lies_about_its_list_sizes_is_refused():
    assert verify_mitm_certificate(_tampered(left_list_bits=100.0)) is False


def test_a_non_minimal_split_is_refused():
    """Split 256 is a real construction, just not the cheapest one."""
    assert verify_mitm_certificate(_tampered(split_index=256)) is False


def test_a_non_minimal_weight_is_refused():
    assert verify_mitm_certificate(
        _tampered(target_weight=16, left_weight=8, right_weight=8)
    ) is False


def test_a_partial_sweep_cannot_present_as_a_full_one():
    cert = _certificate()
    assert verify_mitm_certificate(dataclasses.replace(cert, split_count=cert.n - 2)) is False
    assert verify_mitm_certificate(
        dataclasses.replace(cert, weight_count=cert.max_weight - 1)
    ) is False


def test_impossible_parameters_are_refused_rather_than_raised():
    """A verifier answers; it does not throw on a hostile certificate."""
    cert = _certificate()
    for bad in (
        dataclasses.replace(cert, n=1),
        dataclasses.replace(cert, syndrome_bits=0),
        dataclasses.replace(cert, max_weight=0),
        dataclasses.replace(cert, matched_bits=0),
    ):
        assert verify_mitm_certificate(bad) is False


def test_a_split_index_outside_the_grid_is_refused():
    assert verify_mitm_certificate(_tampered(split_index=0)) is False
    assert verify_mitm_certificate(_tampered(split_index=DOC_PARAMS["n"])) is False


def test_weights_that_do_not_sum_to_the_target_are_refused():
    assert verify_mitm_certificate(_tampered(left_weight=17, right_weight=16)) is False


@pytest.mark.parametrize("npairs", [(32, 32, 4, 8), (16, 8, 4, 3), (64, 64, 8, 20)])
def test_small_tuples_verify_against_an_independent_enumeration(npairs):
    """A second, hand-written sweep agrees with the verifier at toy sizes."""
    n, sb, wmax, mb = npairs
    cert = certify_mitm_attack(n, sb, wmax, mb)
    assert verify_mitm_certificate(cert) is True

    best = math.inf
    for cut in range(1, n):
        for total in range(1, wmax + 1):
            for left in range(max(0, total - (n - cut)), min(cut, total) + 1):
                right = total - left
                lb = math.lgamma(cut + 1) - math.lgamma(left + 1) - math.lgamma(cut - left + 1)
                rb = math.lgamma(n - cut + 1) - math.lgamma(right + 1) - math.lgamma(n - cut - right + 1)
                lb /= math.log(2)
                rb /= math.log(2)
                work = max(max(lb, rb), mb - min(lb, rb))
                best = min(best, work)
    assert math.isclose(cert.attack.work_bits, best, abs_tol=1e-9)


# ------------------------------------------------------- the by-value control

def test_control_the_pre_fix_verifier_accepted_the_lazy_producer():
    """The defect must be present on the blob this fix blames.

    If the pre-fix verifier refused the lazy certificate, the guard above would
    prove nothing about the change.
    """
    prefix_verify, _ = _prefix_verify()

    def lazy(*_args, **_kwargs):
        return MITMCertificate(
            n=DOC_PARAMS["n"], syndrome_bits=DOC_PARAMS["syndrome_bits"],
            max_weight=DOC_PARAMS["max_weight"],
            matched_bits=DOC_PARAMS["matched_bits"],
            attack=MITMAttack(
                target_weight=32, left_weight=16, right_weight=16,
                left_list_bits=124.0, right_list_bits=124.0,
                matched_bits=DOC_PARAMS["matched_bits"],
                work_bits=164.0, expected_pair_excess_bits=84.0, split_index=256,
            ),
            split_count=DOC_PARAMS["n"] - 1,
            weight_count=DOC_PARAMS["max_weight"],
        )

    # The pre-fix body resolves `certify_mitm_attack` from its own globals.
    prefix_verify.__globals__["certify_mitm_attack"] = lazy

    assert prefix_verify(lazy()) is True, (
        "the pre-fix verifier refused the lazy certificate, so it did not have "
        "the defect this fix claims; re-measure before trusting the guard"
    )


def test_control_the_pre_fix_blob_really_called_the_producer():
    """And it must be READING the blob, not a remembered copy of it."""
    try:
        src = subprocess.run(
            ["git", "-C", str(REPO), "cat-file", "blob", PREFIX_BLOB],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        pytest.fail("could not read pre-fix blob %s: %s" % (PREFIX_BLOB, exc))

    start = src.index("def verify_mitm_certificate(")
    end = src.index("\ndef ", start + 5)
    body = textwrap.dedent(src[start:end])

    assert "certify_mitm_attack(" in body, (
        "the pre-fix verifier does not mention the producer, so this fix is "
        "targeting the wrong function"
    )
    assert "mitm_attack_work(" not in body, (
        "the pre-fix verifier already used the lower-level sweep, which "
        "contradicts the measurement this fix is based on"
    )
