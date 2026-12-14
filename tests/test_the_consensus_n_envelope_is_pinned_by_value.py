"""THE CONSENSUS n ENVELOPE WAS ENFORCED IN THREE PLACES AND PINNED IN NONE.

Spec, docs/MQ_POW_SPEC_DRAFT.md section 2:

    n = number of variables = number of equations (square system);
        research range 28..48

MEASURED 2026-12-13 at 7de2707 by mutation, with bytecode caching disabled
(PYTHONDONTWRITEBYTECODE=1, every __pycache__ removed before each run) and a
positive control proving each mutation reached the interpreter:

    baseline (unmutated)                449 passed, 21 skipped, 383 subtests
    verifier.py   128 -> 4096           the two MQ verifier suites: 40 passed,
                                        295 subtests            UNPINNED
    instance.py   128 -> 4096           full suite: 449 passed,
                                        21 skipped, 383 subtests UNPINNED

Loosening the largest legal system by a factor of 32 changed nothing, in either
module, at either boundary. The reason is that every test constructs its
parameters from a value it chose (`MQParams(n=16, ...)`), so the ACCEPTING side
of the envelope is exercised constantly and the REFUSING side — the only side
that can be wrong without breaking a happy path — is exercised by nothing at all.

WHY THIS IS A CONSENSUS DEFECT AND NOT A STYLE ONE. `n` fixes "the indivisible
unit of work" (spec section 2, honest mining). Two independent implementations
agree only if they agree on which n a share may claim: a verifier that accepts
n=200 where another refuses it for the same (header, nonce, x) is a chain split,
not a validation bug. The spec states 28..48; the code enforces 2..128 in three
separate copies (MQParams.__post_init__, _params_are_canonical, derive_system).
Neither number is pinned, and the two disagree, so "which n are legal" is
currently a property of whichever copy ran.

WHAT THIS PIN ASSERTS, and why both halves are needed:

  * the VALUE of each edge, exactly, in all three copies — so a bound cannot
    move while the prose stays still, and three copies cannot drift apart;
  * the BEHAVIOUR at each edge — 2 accepted, 1 refused, 128 accepted,
    129 refused — so the constant is not merely named but drives the boundary;
  * the two boundaries AGREE with each other, since a share rejected by
    MQParams and accepted by derive_system is unreachable-by-construction code
    that no test would otherwise notice;
  * the anti-vacuity arm: an envelope that accepted every integer would pass a
    "rejects 1 and 129" arm, so a mid-range value must be ACCEPTED. A pin made
    only of refusals is satisfied by a broken tool that refuses everything.

The spec sentence is pinned too, in the same style as the target-hash pin: it
must state the research range it means AND the envelope the code enforces, and
say that they are different numbers for different jobs. Before this pin the spec
stated only the research range while the code called 128 "the research envelope",
so a reader deriving the bound from the document would derive the wrong one.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pqmine.mq.instance import MQError, derive_system
from pqmine.mq.verifier import MQParams, _params_are_canonical

# The envelope every copy must enforce. Written out here as literals rather than
# imported from the modules under test: a pin that read the constant it guards
# would pass at any value, which is the exact defect this file exists to close.
LOWEST_LEGAL_N = 2
FIRST_ILLEGAL_LOW_N = 1
HIGHEST_LEGAL_N = 128
FIRST_ILLEGAL_HIGH_N = 129

# The research range the spec names for measurement work. This is NOT the
# envelope; it is the span the parameters were chosen to be studied over.
RESEARCH_LOW = 28
RESEARCH_HIGH = 48


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "docs" / "MQ_POW_SPEC_DRAFT.md").is_file():
            return parent
    raise AssertionError("no docs/MQ_POW_SPEC_DRAFT.md above %s" % here)


def _spec_text() -> str:
    return (_repo_root() / "docs" / "MQ_POW_SPEC_DRAFT.md").read_text(
        encoding="utf-8", errors="replace"
    )


# --------------------------------------------------------------------------
# 1. The verifier's constructor and the verifier's re-check agree on the edges.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [LOWEST_LEGAL_N, RESEARCH_LOW, RESEARCH_HIGH,
                               HIGHEST_LEGAL_N])
def test_the_verifier_accepts_every_legal_n_including_both_edges(n: int) -> None:
    params = MQParams(n=n, target=1 << 255)
    assert params.n == n
    # The consensus boundary re-checks raw values because `frozen` does not stop
    # object.__setattr__; that copy must agree with the constructor's.
    assert _params_are_canonical(params) is True


@pytest.mark.parametrize("n", [FIRST_ILLEGAL_LOW_N, 0, -1,
                               FIRST_ILLEGAL_HIGH_N, 4096])
def test_the_verifier_refuses_every_illegal_n(n: int) -> None:
    with pytest.raises(MQError):
        MQParams(n=n, target=1 << 255)


def test_the_two_verifier_copies_refuse_the_same_n() -> None:
    """The constructor and the boundary re-check are separate code.

    A share can reach verify_share() carrying parameters that were mutated past
    the constructor, which is the only reason the second copy exists. If the two
    describe different envelopes, that defence enforces a bound the chain does
    not, or fails to enforce the one it does.
    """
    for n in (FIRST_ILLEGAL_LOW_N, LOWEST_LEGAL_N, 1, 2, 3, 127,
              HIGHEST_LEGAL_N, FIRST_ILLEGAL_HIGH_N):
        try:
            params = MQParams(n=n, target=1 << 255)
        except MQError:
            # Refused at construction; the boundary copy must also refuse the
            # same raw value, which we hand it by mutation.
            object.__setattr__  # noqa: B018 - documented, not called
            raw = MQParams(n=LOWEST_LEGAL_N, target=1 << 255)
            object.__setattr__(raw, "n", n)
            assert _params_are_canonical(raw) is False, (
                "MQParams refused n=%r but the consensus-boundary re-check "
                "accepted it; the two copies describe different envelopes" % (n,)
            )
        else:
            assert _params_are_canonical(params) is True, (
                "MQParams accepted n=%r but the consensus-boundary re-check "
                "refused it; the two copies describe different envelopes" % (n,)
            )


# --------------------------------------------------------------------------
# 2. derive_system enforces the SAME envelope, measured at both edges.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [LOWEST_LEGAL_N, RESEARCH_LOW, RESEARCH_HIGH,
                               HIGHEST_LEGAL_N])
def test_derive_system_accepts_every_legal_n(n: int) -> None:
    system = derive_system(b"envelope-probe", 0, n)
    assert system.n == n
    # A square system: n equations over n variables, or the profile is not the
    # profile the spec describes and the bound would be guarding the wrong shape.
    assert len(system.polynomials) == n


@pytest.mark.parametrize("n", [FIRST_ILLEGAL_LOW_N, 0, -1,
                               FIRST_ILLEGAL_HIGH_N, 4096])
def test_derive_system_refuses_every_illegal_n(n: int) -> None:
    with pytest.raises(MQError):
        derive_system(b"envelope-probe", 0, n)


def test_the_two_modules_agree_at_both_edges() -> None:
    """MQParams and derive_system must not describe different envelopes.

    verify_share() checks the parameters first and then derives, so a value the
    parameters accept and the derivation refuses is a share no honest miner can
    produce but every node reports differently depending on where it fails.
    Measured over the edges and one step past each.
    """
    for n in (FIRST_ILLEGAL_LOW_N, LOWEST_LEGAL_N, LOWEST_LEGAL_N + 1,
              64, HIGHEST_LEGAL_N - 1, HIGHEST_LEGAL_N, FIRST_ILLEGAL_HIGH_N):
        try:
            MQParams(n=n, target=1 << 255)
            params_ok = True
        except MQError:
            params_ok = False
        try:
            derive_system(b"envelope-probe", 0, n)
            derive_ok = True
        except MQError:
            derive_ok = False
        assert params_ok == derive_ok, (
            "n=%r: MQParams %s it, derive_system %s it -- the verifier and the "
            "instance derivation describe different consensus envelopes"
            % (n, "accepted" if params_ok else "refused",
               "accepted" if derive_ok else "refused")
        )


# --------------------------------------------------------------------------
# 3. Anti-vacuity: a tool that refuses everything satisfies a refusal-only pin.
# --------------------------------------------------------------------------


def test_a_mid_range_n_is_accepted_so_the_pin_is_not_satisfied_by_a_dead_tool() -> None:
    """Every arm above could pass against an implementation that refuses all n.

    The refusals would all raise, the agreement arm would agree on False, and
    the suite would be green over a verifier that cannot verify anything. This
    arm is the one that fails in that world, and it costs three lines.
    """
    params = MQParams(n=64, target=1 << 255)
    assert _params_are_canonical(params) is True
    assert derive_system(b"envelope-probe", 0, 64).n == 64


# --------------------------------------------------------------------------
# 4. The spec states the envelope it enforces, and says it is not the research
#    range. Before this pin the document named only 28..48 while the code
#    called 128 "the research envelope".
# --------------------------------------------------------------------------


def test_the_spec_states_the_enforced_envelope_not_only_the_research_range() -> None:
    doc = _spec_text()
    assert "%d..%d" % (RESEARCH_LOW, RESEARCH_HIGH) in doc, (
        "the spec no longer states its research range %d..%d; the envelope pin "
        "below would then be asserting a distinction the document dropped"
        % (RESEARCH_LOW, RESEARCH_HIGH)
    )
    envelope = re.search(r"envelope[^\n]*?\b%d\b[^\n]*?\b%d\b"
                         % (LOWEST_LEGAL_N, HIGHEST_LEGAL_N), doc)
    assert envelope is not None, (
        "the spec states a research range (%d..%d) but never states the "
        "ENVELOPE the code enforces (%d..%d). A reader deriving the legal n "
        "from this document derives %d, which the code refuses as too small and "
        "would accept only up to %d -- the two numbers answer different "
        "questions and the spec has to say which is which"
        % (RESEARCH_LOW, RESEARCH_HIGH, LOWEST_LEGAL_N, HIGHEST_LEGAL_N,
           RESEARCH_LOW, HIGHEST_LEGAL_N)
    )


def test_the_spec_says_the_envelope_and_the_research_range_differ() -> None:
    """Naming both numbers is not enough; the document must say they differ.

    A reader who finds '28..48' beside '2..128' with no sentence relating them
    has to guess whether one refines the other. The sentence that resolves it is
    what this arm holds in place.
    """
    doc = _spec_text()
    window = re.search(r"envelope", doc)
    assert window is not None
    tail = doc[window.start(): window.start() + 900].lower()
    assert any(word in tail for word in ("not the research range",
                                         "differ", "distinct", "but not",
                                         "wider than", "narrower than")), (
        "the spec names an envelope without saying how it relates to the "
        "research range; a reader cannot tell whether 2..128 refines 28..48 or "
        "contradicts it"
    )


# --------------------------------------------------------------------------
# 5. By-value control: the pre-fix blobs must fail these arms.
# --------------------------------------------------------------------------

PRE_FIX_VERIFIER_BLOB = "72b8d6af0143d8769f52534626da0461831a7dc3"
PRE_FIX_INSTANCE_BLOB = "9e8d3f779ee7e5844df3e91e322ebbf37eb92498"
PRE_FIX_SPEC_BLOB = None  # filled by the control below from git


def _blob(path: str, rev: str) -> str:
    import subprocess

    proc = subprocess.run(
        ["git", "-C", str(_repo_root()), "cat-file", "blob", rev],
        capture_output=True,
    )
    assert proc.returncode == 0, (
        "git cat-file blob %s failed: %s" % (rev, proc.stderr.decode(errors="replace"))
    )
    return proc.stdout.decode("utf-8", errors="replace")


def test_control_the_pre_fix_verifier_states_the_loose_bound() -> None:
    """The control must fail when the defect is present.

    The defect is a 2..128 envelope in the shipped source, so the pre-fix blob
    is required to carry those digits. If it does not, this control is measuring
    the wrong tree and the arms above prove nothing about history.
    """
    old = _blob("pqmine/mq/verifier.py", PRE_FIX_VERIFIER_BLOB)
    assert "2 <= self.n <= 128" in old, (
        "the pre-fix verifier blob does not carry the 2..128 bound; the control "
        "is looking at the wrong bytes and cannot demonstrate the defect existed"
    )
    assert "%d" % HIGHEST_LEGAL_N in old


def test_control_the_pre_fix_instance_states_the_loose_bound() -> None:
    old = _blob("pqmine/mq/instance.py", PRE_FIX_INSTANCE_BLOB)
    assert "if n > 128:" in old, (
        "the pre-fix instance blob does not carry the 128 ceiling; the control "
        "is looking at the wrong bytes"
    )


def test_control_the_pre_fix_spec_never_stated_the_envelope() -> None:
    """The document half of the control.

    Reading the spec at the pre-fix commit, the envelope digits must be ABSENT:
    that absence is the defect this pin's spec arms close. A control that found
    them present would mean the spec already stated the envelope and the arms
    above are pinning something that was never missing.
    """
    import subprocess

    root = _repo_root()
    rev = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "7de2707:docs/MQ_POW_SPEC_DRAFT.md"],
        capture_output=True,
    )
    assert rev.returncode == 0, rev.stderr.decode(errors="replace")
    old = _blob("docs/MQ_POW_SPEC_DRAFT.md", rev.stdout.decode().strip())
    assert re.search(r"envelope[^\n]*?\b%d\b[^\n]*?\b%d\b"
                     % (LOWEST_LEGAL_N, HIGHEST_LEGAL_N), old) is None, (
        "the pre-fix spec already stated the enforced envelope, so this pin's "
        "document arms are not closing a real gap"
    )
