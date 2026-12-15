"""docs/WIRE_CORPUS.md named five `stop_reason` outcomes; the search publishes six.

THE DEFECT, MEASURED 2026-12-14 at 384d690.

docs/WIRE_CORPUS.md, closing paragraph, read before this change:

    Its `stop_reason` distinguishes success, nonce exhaustion, cancellation,
    deadline and retry exhaustion.

What pqmine/search_share.py can publish (read from the source, then driven by
value through ``search_reference``):

    found             a share came back and self-verified
    nonce_budget      the nonce budget ran out with no share -- the DEFAULT
                      (dataclass default ``stop_reason: str = "nonce_budget"``
                      and the loop's own ``stopped = "nonce_budget"``)
    nonce_space       the uint64 nonce space ran out
    cancelled         the cooperative ``cancelled()`` callback fired
    deadline          the monotonic deadline passed
    collision_budget  ``WalkInterrupted("collision_budget")`` -- the retry budget

The doc named five and the code publishes six. The omitted one is
``nonce_budget``: the ordinary "every budgeted nonce was tried and no share
matched" outcome, the value every plain unsuccessful search carries. A reader
mapping the doc's "nonce exhaustion" onto the code could not tell that apart
from ``nonce_space`` -- one means "give me more nonces", the other means "the
uint64 space is finished". The same want-opposite-next-actions class POW_SPEC
section 9 already fixed for ``no_share_basis``.

The pin reads the set of literals the code can place in ``stop_reason`` (AST,
not a second literal in the doc), requires the doc's sentence to name exactly
that set, and proves each one reachable by value. The pre-fix blob is named and
read through ``git cat-file blob`` so the control keeps measuring the document
that was wrong after the fix lands.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import time
from pathlib import Path

import pytest

from pqmine.latency_bound import LatencyParameters
from pqmine.search_share import search_reference
from pqmine.verifier import PoWParams

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "WIRE_CORPUS.md"
SEARCH_SRC = REPO / "pqmine" / "search_share.py"
TRACE_SRC = REPO / "pqmine" / "decoupled_trace.py"

#: docs/WIRE_CORPUS.md as it stood before this correction.
PRE_FIX_BLOB = "f5d8c9d47bd98cfebae12e2c9e7298cfda705dd9"

#: the sentence that states the outcomes, from "Its `stop_reason` distinguishes"
#: to its terminating period, across the paragraph's line wrap.
SENTENCE_RE = re.compile(r"Its `stop_reason` distinguishes(.*?)\.", re.S)


def _stop_reason_literals_in(path: Path) -> set[str]:
    """Every string literal that can land in ReferenceSearchResult.stop_reason.

    Four source shapes can set it: the dataclass default, the nested
    ``stop_reason()`` closure's returns, the ``stopped = "..."`` assignments in
    the loop, and the ``stop_reason="..."`` keyword when a share is found. A
    WalkInterrupted literal in the trace module reaches it through
    ``stopped = str(exc)``.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()

    class V(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if node.name == "stop_reason":
                for n in ast.walk(node):
                    if (isinstance(n, ast.Return) and isinstance(n.value, ast.Constant)
                            and isinstance(n.value.value, str)):
                        found.add(n.value.value)
            self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if (isinstance(node.target, ast.Name) and node.target.id == "stop_reason"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)):
                found.add(node.value.value)
            self.generic_visit(node)

        def visit_Assign(self, node: ast.Assign) -> None:
            if (isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                    and any(isinstance(t, ast.Name) and t.id == "stopped"
                            for t in node.targets)):
                found.add(node.value.value)
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            for kw in node.keywords:
                if (kw.arg == "stop_reason" and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)):
                    found.add(kw.value.value)
            self.generic_visit(node)

    V().visit(tree)
    return found


def _trace_interrupt_literals() -> set[str]:
    """WalkInterrupted("<literal>") reasons -- these also reach stop_reason."""
    tree = ast.parse(TRACE_SRC.read_text(encoding="utf-8"))
    found: set[str] = set()

    class V(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            if (isinstance(node.func, ast.Name) and node.func.id == "WalkInterrupted"
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                found.add(node.args[0].value)
            self.generic_visit(node)

    V().visit(tree)
    return found


def _code_stop_reasons() -> set[str]:
    return _stop_reason_literals_in(SEARCH_SRC) | _trace_interrupt_literals()


def _doc_named(text: str) -> set[str]:
    """Backticked outcome names in the doc's stop_reason sentence."""
    m = SENTENCE_RE.search(text)
    if not m:
        return set()
    body = m.group(1)
    return set(re.findall(r"`([a-z_]+)`", body))


def _doc_text() -> str:
    return io.open(DOC, encoding="utf-8").read()


def _reachable() -> dict[str, str]:
    """Drive search_reference to each outcome and return {requested: observed}."""
    out: dict[str, str] = {}
    fast = LatencyParameters(arena_bits=8, steps=32, write_density=1, cell_bytes=8)

    # found: a tiny profile at matched_bits=4 finds a share inside the budget
    p_found = PoWParams(n_columns=64, syndrome_bits=32, w_max=8, matched_bits=4)
    out["found"] = search_reference(
        b"probe", p_found, fast, target_weight=4, max_nonces=512).stop_reason

    p = PoWParams(matched_bits=8)  # hard enough that one nonce does not match
    out["nonce_budget"] = search_reference(
        b"probe", p, fast, target_weight=4, max_nonces=1).stop_reason
    out["nonce_space"] = search_reference(
        b"probe", p, fast, target_weight=4, first_nonce=2**64 - 3,
        max_nonces=10).stop_reason
    out["deadline"] = search_reference(
        b"probe", p, fast, target_weight=4,
        deadline=time.monotonic() - 1).stop_reason
    out["cancelled"] = search_reference(
        b"probe", p, fast, target_weight=4, cancelled=lambda: True).stop_reason
    out["collision_budget"] = search_reference(
        b"probe", p, LatencyParameters(arena_bits=8, steps=64, write_density=1,
                                       cell_bytes=8),
        target_weight=63, max_nonces=50, max_rehashes_per_step=1).stop_reason
    return out


def test_the_census_finds_the_six_outcomes_the_code_publishes() -> None:
    got = _code_stop_reasons()
    assert got == {"found", "nonce_budget", "nonce_space", "cancelled",
                   "deadline", "collision_budget"}, got


def test_every_one_of_them_is_reachable_by_value() -> None:
    observed = _reachable()
    assert observed == {
        "found": "found",
        "nonce_budget": "nonce_budget",
        "nonce_space": "nonce_space",
        "deadline": "deadline",
        "cancelled": "cancelled",
        "collision_budget": "collision_budget",
    }, observed


def test_the_doc_sentence_names_exactly_the_outcomes_the_code_publishes() -> None:
    named = _doc_named(_doc_text())
    assert named, "the doc no longer states its stop_reason outcomes; the pin is measuring nothing"
    assert named == _code_stop_reasons(), (
        f"docs/WIRE_CORPUS.md names {sorted(named)} but the search publishes "
        f"{sorted(_code_stop_reasons())}"
    )


def test_the_doc_sentence_still_names_a_subset_when_one_name_is_dropped() -> None:
    """Mutation control: removing a name from the sentence must be visible."""
    text = _doc_text()
    mutated = text.replace("(`nonce_budget`)", "(the budget)")
    assert mutated != text, "the mutation did not hit the sentence"
    named = _doc_named(mutated)
    assert named != _code_stop_reasons(), "dropping nonce_budget from the doc was not caught"
    assert "nonce_budget" not in named


def test_control_the_pre_fix_blob_named_fewer_outcomes() -> None:
    """THE CONTROL. The pre-fix doc names no code identifiers at all."""
    blob = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "blob", PRE_FIX_BLOB],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert blob.returncode == 0, blob.stderr
    pre = _doc_named(blob.stdout)
    assert "nonce_budget" not in pre
    assert pre != _code_stop_reasons(), (
        "the pre-fix blob already named the same set; the control proves nothing"
    )
