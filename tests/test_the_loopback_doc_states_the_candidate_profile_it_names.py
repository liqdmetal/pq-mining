"""THE LOOPBACK DOC NAMED A CANDIDATE PROFILE THE TREE DOES NOT DEFINE.

docs/LOOPBACK_TESTNET.md:110-114, in its toy-parameters section::

    Those parameters are for a quick local chain only. They are not comparable to
    the candidate profile (`n=512`, `w_max=60`, `t=256`) and must not be used as a
    security result.

``pqmine/profiles.py::candidate_128_profile`` -- the only candidate the launcher
will accept, reached by ``--profile candidate-128`` -- defines::

    n_columns=2304, syndrome_bits=1152, w_max=60, matched_bits=392

Two of the three numbers the doc prints are wrong (n 512 -> 2304, t 256 -> 392);
w_max=60 is the only one that matches. ``docs/POW_SPEC.md:165``,
``docs/RELEASE_ARTIFACT.md:57`` and ``README.md:121`` all say n=2304 / 392, so
this is the one document out of step.

LOOPBACK_TESTNET.md is read by no test in the tree (grep for the filename over
tests/*.py finds nothing), which is why the wrong triple could sit there. The
candidate numbers are checkable by value, so they are pinned here: the doc must
state the profile the code builds, read from the profile object itself rather
than from a second literal.

The pre-fix blob is named and read THROUGH ``git cat-file blob`` by value, never
``HEAD:``, so the control keeps measuring the document that was wrong after the
fix lands.
"""

from __future__ import annotations

import io
import re
import subprocess
from pathlib import Path

import pytest

from pqmine.profiles import candidate_128_profile

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "LOOPBACK_TESTNET.md"

#: docs/LOOPBACK_TESTNET.md as it stood before this correction.
PRE_FIX_BLOB = "2bd2e5b1bb7dc0e29c0a1e102502a5e303d15c82"

#: ``the candidate profile (`n=512`, `w_max=60`, `t=256`)`` -- the parenthetical
#: after the words "candidate profile". Tolerates the markdown backticks and the
#: line wrap the paragraph uses.
CANDIDATE_TRIPLE_RE = re.compile(
    r"candidate profile\s*\((.*?)\)", re.S
)


def _strip_md(text: str) -> str:
    return text.replace("`", "")


def _parse_candidate_triple(text: str) -> dict[str, int] | None:
    """{n, w_max, t} as the sentence states them, or None if it cannot be read."""
    m = CANDIDATE_TRIPLE_RE.search(text)
    if not m:
        return None
    inner = _strip_md(m.group(1))
    out: dict[str, int] = {}
    for key, pat in (("n", r"\bn\s*=\s*(\d+)"),
                     ("w_max", r"\bw_max\s*=\s*(\d+)"),
                     ("t", r"\bt\s*=\s*(\d+)")):
        km = re.search(pat, inner)
        if km:
            out[key] = int(km.group(1))
    if set(out) != {"n", "w_max", "t"}:
        return None
    return out


def _doc_text() -> str:
    return io.open(DOC, encoding="utf-8").read()


def _code_triple() -> dict[str, int]:
    p = candidate_128_profile().params
    return {"n": p.n_columns, "w_max": p.w_max, "t": p.matched_bits}


def test_the_doc_states_a_candidate_triple_at_all() -> None:
    """A parse that finds nothing must not read as agreement."""
    stated = _parse_candidate_triple(_doc_text())
    assert stated is not None, (
        "docs/LOOPBACK_TESTNET.md no longer states a candidate profile triple; "
        "the pin is now measuring nothing"
    )


def test_the_doc_triple_is_the_profile_the_code_builds() -> None:
    stated = _parse_candidate_triple(_doc_text())
    assert stated is not None
    code = _code_triple()
    assert stated == code, (
        "docs/LOOPBACK_TESTNET.md states candidate %r but "
        "pqmine.profiles.candidate_128_profile() defines %r" % (stated, code)
    )


def test_the_doc_names_the_profile_the_launcher_accepts() -> None:
    """The launcher's --profile candidate-128 calls this screen; its name must
    be the one the doc's --profile line points at."""
    assert candidate_128_profile().name == "candidate-2304-unreviewed"


def test_the_code_triple_is_not_trivially_small_or_empty() -> None:
    """Anti-vacuity: a profile with zeroed params would make the comparison
    above pass only if the doc also said zero."""
    code = _code_triple()
    assert code["n"] >= 512 and code["w_max"] >= 32 and code["t"] >= 128, code


def test_control_the_pre_fix_doc_states_a_different_triple() -> None:
    """THE CONTROL. The pre-fix blob names n=512 and t=256 while the code builds
    2304 and 392, so applying the same comparison to it must NOT agree."""
    blob = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert blob.returncode == 0, blob.stderr
    pre = _parse_candidate_triple(blob.stdout)
    assert pre is not None, "the pre-fix blob does not state a candidate triple"
    assert pre != _code_triple(), (
        "the pre-fix blob already matched the code's candidate profile; the "
        "control cannot fail and proves nothing"
    )
    assert pre["n"] == 512 and pre["t"] == 256, pre
