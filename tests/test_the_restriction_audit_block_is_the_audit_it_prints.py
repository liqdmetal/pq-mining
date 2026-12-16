"""THE RESTRICTED-SUPPORT AUDIT BLOCK IN docs/RESTRICTION_AUDIT.md WAS NOT READ BY ANY TEST.

MEASURED 2026-12-16 at c826f2c on C:/REPOS/pq-mining.

`docs/RESTRICTION_AUDIT.md` prints a "Current toy run (nonce-derived columns)"
block: thirteen figures under the header name `v2-audit`. Nothing in tests/ or
pqmine/ compared those figures with what the audit code computes; the doc named
only `pytest tests/test_restriction_trace.py -q` as its reproduction, and that
test never calls `full_audit` at these parameters and prints nothing.

The block IS reproducible, by value, from:

    full_audit(b"v2-audit",
               SDPParameters(n=512, k=256, weight=32),
               LatencyParameters(arena_bits=12, steps=400),
               target_weight=32, w_max=32)

    selected weight 36   parity-effective 36   weight ratio 1.0
    column chi2/df 0.9147   selected samples 506
    syndrome samples 256   distinct 256   expected 256.0   shared path suffix 0
    failures []

The pre-fix blob 3b61be57 (before 078870a) carried an older block: header
`actual-decoupled`, selected weight 26, chi2/df 0.9185, and no `selected
samples` line. That blob is the by-value control: the same reader grades it red
against the current audit, so the guard is proven able to see drift.

ARMS
  1. every figure in the doc block equals what `full_audit` computes at the
     doc's own parameters (by value, never a literal);
  2. the doc names the entry point and parameters the block comes from, so two
     implementations can agree on what was run;
  3. anti-vacuity: a different header or weight must move at least one figure,
     so the arm is comparing against a live calculation;
  4. by-value control on pre-fix blob 3b61be57: its block fails the same
     comparison (selected weight 26 where the code gives 36);
  5. mutation: changing one doc figure in memory is reported as a mismatch.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from pqmine.codebased import SDPParameters
from pqmine.latency_bound import LatencyParameters
from pqmine.restriction_attack import full_audit

REPO_ROOT = Path(__file__).resolve().parents[1]
PRE_FIX_DOC_BLOB = "3b61be570874b00b68c6015fb061fca57083936b"
HEADER = b"v2-audit"
SDP = SDPParameters(n=512, k=256, weight=32)
LATENCY = LatencyParameters(arena_bits=12, steps=400)


def _doc() -> str:
    path = REPO_ROOT / "docs" / "RESTRICTION_AUDIT.md"
    assert path.is_file(), "docs/RESTRICTION_AUDIT.md is missing; the pin read nothing"
    return path.read_text(encoding="utf-8")


def _blob(sha: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", sha],
        capture_output=True,
    )
    assert out.returncode == 0, out.stderr.decode(errors="replace")
    return out.stdout.decode("utf-8", errors="replace")


def _block(text: str) -> dict[str, str]:
    """The ```text block that follows 'Current toy run', as {label: value}."""
    m = re.search(r"Current toy run[^\n]*\n\s*```text\n(.*?)```", text, re.S)
    assert m, "no 'Current toy run' text block in RESTRICTION_AUDIT.md"
    out = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"\s{2,}", line, maxsplit=1)
        assert len(parts) == 2, "unparsed block line: %r" % line
        out[parts[0].strip()] = parts[1].strip()
    return out


def _computed(header: bytes = HEADER, sdp: SDPParameters = SDP) -> dict[str, str]:
    r = full_audit(header, sdp, LATENCY, target_weight=sdp.weight, w_max=sdp.weight)
    bias, cycles, conc, conv = (
        r["column_bias"], r["cycles"], r["concentration"], r["convergence"],
    )
    return {
        "header": header.decode(),
        "n,k,w": "%d,%d,%d" % (sdp.n, sdp.k, sdp.weight),
        "arena_bits,steps": "%d,%d" % (LATENCY.arena_bits, LATENCY.steps),
        "audit failures": "[]" if not r["failures"] else ", ".join(r["failures"]),
        "selected weight": str(cycles["selected_weight"]),
        "parity-effective": str(cycles["effective_weight"]),
        "weight ratio": str(round(cycles["weight_collapse_ratio"], 3)),
        "column chi2/df": "%.4f" % bias["chi_square_per_df"],
        "selected samples": str(bias["samples"]),
        "syndrome samples": str(conc["samples"]),
        "syndrome distinct": str(conc["distinct_syndromes"]),
        "expected distinct": "%.1f" % conc["expected_distinct"],
        "shared path suffix": str(conv["max_shared_suffix"]),
    }


def _mismatches(doc_block: dict[str, str], computed: dict[str, str]) -> list[str]:
    out = []
    for k, v in computed.items():
        if k not in doc_block:
            out.append("%s missing from doc" % k)
        elif doc_block[k] != v:
            out.append("%s: doc %r != computed %r" % (k, doc_block[k], v))
    return out


def test_the_doc_block_is_the_audit_the_code_computes() -> None:
    """GUARD. Every figure in the printed block equals full_audit's output."""
    doc = _block(_doc())
    comp = _computed()
    bad = _mismatches(doc, comp)
    assert not bad, "RESTRICTION_AUDIT.md toy run drifts from full_audit:\n" + "\n".join(bad)


def test_the_doc_names_the_parameters_the_block_came_from() -> None:
    """GUARD. Two implementations can only agree if the doc states the call."""
    text = _doc()
    for needle in ("full_audit", "SDPParameters(n=512, k=256, weight=32)",
                   "LatencyParameters(arena_bits=12, steps=400)", 'b"v2-audit"'):
        assert needle in text, "RESTRICTION_AUDIT.md does not name %r" % needle


def test_a_different_weight_moves_a_figure() -> None:
    """ANTI-VACUITY. The comparison must be against a live calculation."""
    other = SDPParameters(n=512, k=256, weight=8)
    comp = _computed(sdp=other)
    base = _computed()
    moved = [k for k in base if base[k] != comp[k] and k not in ("n,k,w",)]
    assert moved, "changing the SDP weight moved no audit figure; the arm compares a constant"


def test_pre_fix_blob_block_fails_the_same_comparison() -> None:
    """BY-VALUE CONTROL. The pre-fix doc states figures the code does not produce."""
    old = _block(_blob(PRE_FIX_DOC_BLOB))
    bad = _mismatches(old, _computed())
    assert bad, "pre-fix blob %s already matches the current audit; the pin measures nothing" % PRE_FIX_DOC_BLOB[:12]
    assert old.get("selected weight") == "26", old.get("selected weight")
    assert old.get("column chi2/df") == "0.9185", old.get("column chi2/df")


def test_a_mutated_doc_figure_is_reported() -> None:
    """MUTATION. One changed figure in memory must be flagged."""
    doc = _block(_doc())
    comp = _computed()
    doc["selected samples"] = str(int(doc["selected samples"]) + 1)
    assert _mismatches(doc, comp), "a +1 mutation to selected samples was not flagged"
    del doc["column chi2/df"]
    assert any("missing" in m for m in _mismatches(doc, comp)), "a missing line was not flagged"
