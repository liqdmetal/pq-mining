"""THE DOCS STATE THE MITM CUT AND WEIGHTS, AND NO DOC ARM READ THEM.

MEASURED 2026-12-15 at dc3c1e6 on C:/REPOS/pq-mining.

`pqmine/bounded_work.py::mitm_attack_work(512, 256, 32, 164)` sweeps every
two-list cut and reports

    split_index = 215   (so the right side is 512 - 215 = 297)
    left_weight = 17    right_weight = 15
    work_bits   = 82.44609377064397

Three docs state those three numbers as the published attack accounting:

    docs/POW_SPEC.md:120            `215/297` column split, weights `17/15`
    docs/RELEASE_ARTIFACT.md:47     (cut 215/297, weights 17/15)
    docs/RESTRICTED_WORK_ATTACK.md  best split index: 215 / 297
                                    left/right list weights: 17 / 15
                                    best cut: 215 / 297 (symmetric)
                                    best left/right weights: 17 / 15

WHAT ALREADY EXISTS AND WHAT DOES NOT. The work-BIT figure is pinned by
tests/test_the_mitm_bound_in_the_audit_docs_is_the_swept_one.py: two docs are
compared by value to `mitm_attack_work().work_bits`. The CUT and the WEIGHTS
are asserted on the CODE side only (test_bounded_work.py:26 `split_index == 215`)
and no doc arm compares them. The one doc pin that mentions 215 does so in a
docstring comment; it never reads `215 / 297` out of a doc.

So the three docs could drift to any cut or any weight pair — or back to the
pre-sweep midpoint 16/16 that RESTRICTED_WORK_ATTACK.md carried before the
sweep — and the suite stayed green.

WHY IT MATTERS ON THIS LANE. The cut and the weight split are what make the
w_max=32 bound READABLE: the attack only exists because the winning cut puts
17 of the 32 accepted columns on the left and 15 on the right, and the cut is
215 of 512 cells. A reader budgeting a re-run against a wrong cut enumerates
the wrong two lists. The 16/16 pair is the pre-sweep midpoint accounting, the
same superseded figure the bit-bound pin retired: it is a tolerance witness
that the old split was symmetric and the swept one is not (17/15, 215/297).

WHAT THIS PINS
--------------
  1. the sweep still computes cut 215 / 297 and weights 17 / 15 at the
     recommended profile (a code arm registers the number the docs are
     compared to);
  2. each of the three docs states BOTH halves of the cut and BOTH weights,
     compared by VALUE to the sweep, so a doc that drifts reddens with no edit
     to this file;
  3. anti-vacuity: a different matched_bits moves the computed cut, so the
     comparison is against a live calculation and not a literal repeated here;
  4. by-value control on the pre-sweep doc blob 8f837890: it carries the
     16/16 pair and no 215, so the same reader returns a MISMATCH verdict on
     pre-fix text -- the control asserts the defect is present, not a story;
  5. mutation control: perturbing one stated figure in the text is caught.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from pqmine.bounded_work import mitm_attack_work

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The recommended profile the docs quote the MITM accounting at.
PROFILE = (512, 256, 32, 164)

#: Pre-sweep RESTRICTED_WORK_ATTACK.md blob. Literal object id, never a
#: revision expression, so the control keeps reading the same bytes.
PRE_SWEEP_BLOB = "8f837890bb27cf8323cde94e790b75c0689781d8"

DOCS = ("POW_SPEC.md", "RELEASE_ARTIFACT.md", "RESTRICTED_WORK_ATTACK.md")


def _doc(name: str) -> str:
    path = REPO_ROOT / "docs" / name
    assert path.is_file(), "doc %s is missing; the pin read nothing" % (path,)
    return path.read_text(encoding="utf-8")


def _blob(sha: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", sha],
        capture_output=True,
    )
    assert out.returncode == 0, (
        "git cat-file blob %s failed: %s"
        % (sha, out.stderr.decode(errors="replace"))
    )
    return out.stdout.decode("utf-8", errors="replace")


# --- readers ---------------------------------------------------------------
# Each reader returns the (cut, weights) pair a doc states, or None when the
# sentence form this pin knows has moved or been reworded. The three docs use
# three different layouts, so there are three readers; each one is narrow on
# purpose.

def _pow_spec_cut(t: str):
    m = re.search(r"`(\d+)/(\d+)`\s*\n?\s*column split", t)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _pow_spec_weights(t: str):
    m = re.search(r"support weights\s*`(\d+)/(\d+)`", t)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _release_cut(t: str):
    m = re.search(r"\(cut\s+(\d+)/(\d+),\s*weights\s+(\d+)/(\d+)\)", t)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _release_weights(t: str):
    m = re.search(r"\(cut\s+(\d+)/(\d+),\s*weights\s+(\d+)/(\d+)\)", t)
    return (int(m.group(3)), int(m.group(4))) if m else None


def _work_attack_cut(t: str):
    m = re.search(r"best split index:\s+(\d+)\s*/\s*(\d+)", t)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _work_attack_weights(t: str):
    m = re.search(r"left/right list weights:\s+(\d+)\s*/\s*(\d+)", t)
    return (int(m.group(1)), int(m.group(2))) if m else None


READERS = {
    "POW_SPEC.md": (_pow_spec_cut, _pow_spec_weights),
    "RELEASE_ARTIFACT.md": (_release_cut, _release_weights),
    "RESTRICTED_WORK_ATTACK.md": (_work_attack_cut, _work_attack_weights),
}


def _swept(n, syndrome, weight, matched):
    a = mitm_attack_work(n, syndrome, weight, matched)
    return (a.split_index, n - a.split_index), (a.left_weight, a.right_weight)


def _verdict(t: str, doc_name: str):
    """(cut_match, weights_match, stated_cut, stated_weights)."""
    cut_r, wt_r = READERS[doc_name]
    stated_cut = cut_r(t)
    stated_weights = wt_r(t)
    cut, weights = _swept(*PROFILE)
    return (
        stated_cut == cut,
        stated_weights == weights,
        stated_cut,
        stated_weights,
    )


# --- guards ----------------------------------------------------------------

def test_the_sweep_still_computes_the_cut_the_docs_quote() -> None:
    """GUARD (code side). The number the docs are compared to is live."""
    cut, weights = _swept(*PROFILE)
    assert cut == (215, 297), cut
    assert weights == (17, 15), weights


@pytest.mark.parametrize("doc_name", DOCS)
def test_the_doc_states_the_swept_cut(doc_name: str) -> None:
    """GUARD (doc side). Cut stated = cut swept, by VALUE."""
    cut_ok, _, stated_cut, _ = _verdict(_doc(doc_name), doc_name)
    assert stated_cut is not None, (
        "%s no longer states a cut in the form this pin reads; the sentence "
        "moved or was reworded" % doc_name
    )
    assert cut_ok, "%s states the cut %s; the sweep computes %s" % (
        doc_name,
        stated_cut,
        _swept(*PROFILE)[0],
    )


@pytest.mark.parametrize("doc_name", DOCS)
def test_the_doc_states_the_swept_weights(doc_name: str) -> None:
    """GUARD (doc side). Weights stated = weights swept, by VALUE. 17/15 is
    ASYMMETRIC: the pre-sweep doc carried the symmetric 16/16 pair."""
    _, wt_ok, _, stated_weights = _verdict(_doc(doc_name), doc_name)
    assert stated_weights is not None, (
        "%s no longer states the weight pair in the form this pin reads"
        % doc_name
    )
    assert wt_ok, "%s states the weights %s; the sweep computes %s" % (
        doc_name,
        stated_weights,
        _swept(*PROFILE)[1],
    )


def test_the_cut_moves_with_the_profile() -> None:
    """ANTI-VACUITY. A different matched_bits must move the computed cut."""
    cut_a, _ = _swept(*PROFILE)
    cut_b, _ = _swept(512, 256, 32, 160)
    assert cut_b != cut_a, (
        "changing matched_bits did not move the swept cut (%s vs %s); the doc "
        "arms would compare against a literal rather than a calculation"
        % (cut_a, cut_b)
    )


def test_control_the_pre_sweep_doc_blob_mismatches() -> None:
    """BY-VALUE CONTROL. On the pre-sweep blob the same reader finds 16 / 16
    weights and no 215/297 cut, so the guard would have been red before the
    sweep was published."""
    pre = _blob(PRE_SWEEP_BLOB)
    cut_ok, wt_ok, stated_cut, stated_weights = _verdict(
        pre, "RESTRICTED_WORK_ATTACK.md"
    )
    assert stated_weights == (16, 16), stated_weights
    assert not wt_ok, "the pre-sweep weights should not match 17/15"
    assert "215" not in pre, "the pre-sweep blob should not state 215"
    assert stated_cut != (215, 297), stated_cut


def test_mutation_control_a_perturbed_cut_is_caught() -> None:
    """MUTATION CONTROL. If a doc's cut drifted one cell the guard reddens."""
    t = _doc("RESTRICTED_WORK_ATTACK.md")
    assert "215 / 297" in t, "the sentence this control perturbs is gone"
    mutated = t.replace("215 / 297", "216 / 296", 1)
    assert mutated != t
    cut_ok, _, stated_cut, _ = _verdict(mutated, "RESTRICTED_WORK_ATTACK.md")
    assert not cut_ok, "a perturbed cut stayed green: %s" % (stated_cut,)


def test_mutation_control_a_perturbed_weight_pair_is_caught() -> None:
    """MUTATION CONTROL. The symmetric pair is the pre-sweep value and must
    NOT pass this guard."""
    t = _doc("POW_SPEC.md")
    mutated = t.replace("support weights `17/15`", "support weights `16/16`", 1)
    assert mutated != t
    _, wt_ok, _, stated_weights = _verdict(mutated, "POW_SPEC.md")
    assert not wt_ok, "the pre-sweep 16/16 pair passed: %s" % (
        stated_weights,
    )
