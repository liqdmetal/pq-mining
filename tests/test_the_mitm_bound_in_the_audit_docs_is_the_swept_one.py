"""TWO DOCS STILL QUOTED THE SUPERSEDED 83.06-BIT MITM BOUND, AND ONE OF THEM
CONTRADICTED ITSELF IN THE SAME FILE.

MEASURED 2026-12-14 at 3f20a05 on C:/REPOS/pq-mining.

`pqmine/bounded_work.py` `mitm_attack_work(512, 256, 32, 164)` sweeps every
two-list cut and returns

    work_bits = 82.44609377064397   split_index = 215   weights 17/15

Passing `split_index=256` (the midpoint-only accounting the sweep replaced)
returns 83.05951932360989 -- the 83.06 the two docs were still printing.

WHAT THE TREE SAID, three places, two numbers:

    docs/POW_SPEC.md:120          82.4461 bits ... 25/297 column split   (swept)
    docs/RELEASE_ARTIFACT.md:46   about 82.4461 work bits                (swept)
    README.md:42, FAQ.md:28       82.45-bit attack upper bound           (swept)
    docs/MQ_POW_COMPARISON.md     82.45                                  (swept)
    docs/RESTRICTED_WORK_ATTACK.md:65
        "Sweeping all two-list cuts lowers the former midpoint-only 83.06-bit
         attack upper bound to 82.45 bits."                              (swept)
    docs/RESTRICTED_WORK_ATTACK.md:98
        "The generic MITM result remains an **83.06-bit attack upper bound on
         any security claim**"                                          STALE
    docs/RESTRICTION_AUDIT.md:58
        "The only published work figure remains the simple bounded two-list MITM
         estimate: **83.06-bit upper bound** at `t=164`"               STALE

So RESTRICTED_WORK_ATTACK.md stated in one section that the sweep lowered 83.06
to 82.45 and in its Interpretation section that the bound "remains 83.06". A
reader arriving at the Interpretation -- the section that states what the audit
means -- took the superseded figure as the published hardness, 0.61 bits worse
than the code computes.

WHY IT MATTERS ON THIS LANE. The MITM figure is the only published work number
for Chitin v2; it is the number the comparison table, the README and the FAQ all
quote as the attack upper bound. A stale copy in an audit doc is the copy a
reviewer reads when checking the hardness claim.

FIX. Both stale sentences state 82.446 and name the sweep that superseded the
midpoint-only 83.06; the RESTRICTED_WORK_ATTACK.md sentence also says the
midpoint figure must not be quoted as the bound. The 83.06 mentions that remain
are the ones that describe it AS superseded (line 65 and the new clause), which
is the correct use of a retired number.

PIN. tests/test_the_mitm_bound_in_the_audit_docs_is_the_swept_one.py. Each arm
reads the figure from `mitm_attack_work` and compares the doc sentence to it by
VALUE, so a doc that drifts from the code reddens without anyone editing the
test. Controls are BY VALUE on the pre-fix blobs 597cbc54 and 6646cb3c: each
must still carry 83.06 and must NOT carry 82.446, so the defect is recorded as
measured rather than as a story. Anti-vacuity: a different matched_bits must
move the computed number, so the arm is comparing against a live calculation
and not a constant this file also hard-codes.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from pqmine.bounded_work import mitm_attack_work

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The pre-fix doc blobs. Literal object ids, never a revision expression, so
#: the controls keep reading the same bytes when HEAD moves.
PRE_FIX_WORK_ATTACK_BLOB = "597cbc544e36df88d41ab6bd9263952e054ea889"
PRE_FIX_AUDIT_BLOB = "6646cb3cb68b19a8fd5d83ff25a95288704f2468"

#: The recommended profile the docs quote the bound at.
PROFILE = (512, 256, 32, 164)

#: The swept optimum, as `mitm_attack_work` computes it. Named here only so the
#: test can assert the CODE still produces it; the doc arms compare the doc
#: text against the computed value, never against this literal.
SWEPT_WORK_BITS = 82.44609377064397
MIDPOINT_WORK_BITS = 83.05951932360989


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
        "git cat-file blob %s failed: %s" % (sha, out.stderr.decode(errors="replace"))
    )
    return out.stdout.decode("utf-8", errors="replace")


def _figure_in(text: str) -> list[float]:
    """Every `82.xxx`/`83.xxx`-shaped MITM figure a doc states, in order."""
    return [float(m) for m in re.findall(r"\b(8[0-9]\.\d{2,6})\b", text)]


def test_the_code_still_computes_the_swept_figure() -> None:
    """GUARD. The number the docs are compared to must be the swept optimum."""
    n, syndrome, weight, matched = PROFILE
    swept = mitm_attack_work(n, syndrome, weight, matched)
    assert swept.work_bits == pytest.approx(SWEPT_WORK_BITS, abs=1e-9), swept.work_bits
    assert swept.split_index == 215, swept.split_index
    assert (swept.left_weight, swept.right_weight) == (17, 15), (
        swept.left_weight, swept.right_weight,
    )


def test_the_midpoint_only_cut_is_the_retired_figure() -> None:
    """GUARD. 83.06 is what the midpoint-only accounting gives, and it is worse."""
    n, syndrome, weight, matched = PROFILE
    mid = mitm_attack_work(n, syndrome, weight, matched, split_index=n // 2)
    assert mid.work_bits == pytest.approx(MIDPOINT_WORK_BITS, abs=1e-9), mid.work_bits
    swept = mitm_attack_work(n, syndrome, weight, matched)
    assert mid.work_bits > swept.work_bits, (
        "the midpoint-only accounting is not worse than the sweep, so the "
        "sweep's story is wrong"
    )


def test_the_sweep_moves_with_the_profile() -> None:
    """ANTI-VACUITY. A different matched_bits must move the number."""
    n, syndrome, weight, _ = PROFILE
    other = mitm_attack_work(n, syndrome, weight, 160)
    assert other.work_bits != pytest.approx(SWEPT_WORK_BITS, abs=1e-3), (
        "changing matched_bits did not move the figure; the arm would compare "
        "a doc against a constant rather than a calculation"
    )


def _work_attack_bound(text: str) -> float | None:
    """The figure the Interpretation bullet states, read the way the guard reads."""
    m = re.search(
        r"generic MITM result remains an \*\*([0-9.]+)-bit attack upper bound",
        text,
    )
    return float(m.group(1)) if m else None


def _audit_bound(text: str) -> float | None:
    """The figure RESTRICTION_AUDIT.md's published-work bullet states."""
    m = re.search(r"\*\*([0-9.]+)-bit upper bound\*\*", text)
    return float(m.group(1)) if m else None


def test_the_work_attack_doc_states_the_swept_bound_in_its_interpretation() -> None:
    """GUARD. The Interpretation section's bullet must quote the swept figure."""
    stated = _work_attack_bound(_doc("RESTRICTED_WORK_ATTACK.md"))
    assert stated is not None, (
        "RESTRICTED_WORK_ATTACK.md no longer states the MITM bound in the "
        "form this pin reads; the sentence moved or was reworded"
    )
    swept = mitm_attack_work(*PROFILE).work_bits
    assert abs(stated - swept) < 0.01, (
        "the Interpretation bullet states a %.3f-bit bound; mitm_attack_work "
        "computes %.6f" % (stated, swept)
    )


def test_the_audit_doc_states_the_swept_bound() -> None:
    """GUARD. RESTRICTION_AUDIT.md's published-work bullet."""
    stated = _audit_bound(_doc("RESTRICTION_AUDIT.md"))
    assert stated is not None, (
        "RESTRICTION_AUDIT.md no longer states a bit upper bound in the form "
        "this pin reads"
    )
    swept = mitm_attack_work(*PROFILE).work_bits
    assert abs(stated - swept) < 0.01, (
        "RESTRICTION_AUDIT.md states a %.3f-bit bound; mitm_attack_work "
        "computes %.6f" % (stated, swept)
    )


def test_neither_doc_states_83_06_as_the_bound() -> None:
    """GUARD. The retired midpoint figure must not be presented as the bound."""
    for name in ("RESTRICTED_WORK_ATTACK.md", "RESTRICTION_AUDIT.md"):
        text = _doc(name)
        for line in text.splitlines():
            if "83.06" not in line and "83.059" not in line:
                continue
            lowered = line.lower()
            # The retired figure may only appear where it is named as retired.
            assert ("superseded" in lowered or "former" in lowered
                    or "midpoint" in lowered or "retired" in lowered), (
                "%s names 83.06 on a line that does not mark it as the "
                "superseded midpoint-only figure: %r" % (name, line.strip())
            )


def test_control_the_pre_fix_blobs_state_the_retired_figure() -> None:
    """BY-VALUE CONTROL. The same guards, run on the pre-fix blobs, read 83.06.

    RESTRICTED_WORK_ATTACK.md states 82.446 in its baseline block already, so
    the control is scoped to the sentence the guard reads -- the Interpretation
    bullet -- rather than to the whole file. That scoping is the point: the
    pre-fix file held BOTH numbers and the bullet a reader arrives at was the
    stale one.
    """
    swept = mitm_attack_work(*PROFILE).work_bits

    pre_attack = _blob(PRE_FIX_WORK_ATTACK_BLOB)
    stated = _work_attack_bound(pre_attack)
    assert stated == pytest.approx(83.06, abs=0.01), (
        "the pre-fix RESTRICTED_WORK_ATTACK.md Interpretation bullet reads %r, "
        "not the retired 83.06; this control measures nothing" % (stated,)
    )
    assert abs(stated - swept) > 0.01, (
        "the pre-fix bullet already agrees with the swept figure, so the fix "
        "closed nothing"
    )

    pre_audit = _blob(PRE_FIX_AUDIT_BLOB)
    stated_audit = _audit_bound(pre_audit)
    assert stated_audit == pytest.approx(83.06, abs=0.01), (
        "the pre-fix RESTRICTION_AUDIT.md bullet reads %r, not 83.06"
        % (stated_audit,)
    )
    assert abs(stated_audit - swept) > 0.01, (
        "the pre-fix audit bullet already agrees with the swept figure"
    )


def test_control_the_pre_fix_work_attack_blob_contradicts_itself() -> None:
    """BY-VALUE CONTROL. The pre-fix file held BOTH numbers in one document."""
    pre = _blob(PRE_FIX_WORK_ATTACK_BLOB)
    assert pre.count("83.06") >= 2, (
        "the pre-fix RESTRICTED_WORK_ATTACK.md no longer carries the "
        "sweep-lowered-it line AND the remains-it line"
    )
    assert "82.45" in pre, "the pre-fix blob does not state 82.45 anywhere"


def test_control_the_pre_fix_audit_blob_is_the_one_with_the_stale_bound() -> None:
    """BY-VALUE CONTROL. The audit blob states 83.06 as the only figure."""
    pre = _blob(PRE_FIX_AUDIT_BLOB)
    figures = _figure_in(pre)
    assert 83.06 in figures, figures
    assert not any(abs(f - SWEPT_WORK_BITS) < 0.01 for f in figures), figures
