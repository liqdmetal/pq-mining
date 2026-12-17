"""The MQ spec draft cited a Chitin GPU ratio of 4.5-16x that the tree never measured.

MEASURED 2026-12-16 at e10f069 (research/chitin-mq), docs/MQ_POW_SPEC_DRAFT.md
blob 0a12e292. The draft's open-questions list read:

    - GPU advantage for FES is expected to be large; quantify it against
      Chitin's measured 4.5-16x.

Three things are wrong in that one line, all checkable against the repo's own
§6 table:

  1. No 4.5 exists anywhere in the tree. The chip projection column in
     docs/POW_SPEC.md §6 holds 16.3x (K=1024), 8.4x (K=2048), 7.9x (K=8192),
     and docs/MQ_POW_COMPARISON.md:249 states the same range as "7.9-16.3x".
     The lower bound 4.5 names no measurement, no commit, no log.
  2. "measured" is the word POW_SPEC §6 is careful to refuse: the table is a
     synthetic per-unit extrapolation (1 core vs 1 SM, x 82/12) and the doc
     says in the same section the ratio is "a projection, not a measured
     whole-chip ratio or upper bound".
  3. Nothing read the sentence: no test in tests/*.py opens the ratio claim
     (grep for 4.5 over tests/ returned 0 files), so it could stay wrong with
     the suite green.

The sentence now reads:

    - GPU advantage for FES is expected to be large; quantify it against
      Chitin's projected 7.9-16.3x chip ratio (docs/POW_SPEC.md §6 -- synthetic
      per-unit extrapolation, not a whole-chip measurement).

THIS FILE PINS
  1. the chip range the draft cites is the range derived from POW_SPEC §6's own
     table (parse the table rows, not a literal pair);
  2. MQ_POW_COMPARISON.md's stated range is the same derived range, so the two
     docs cannot drift apart;
  3. the draft no longer calls the ratio "measured" and no longer prints 4.5x;
  4. anti-vacuity: the per-unit column is also parsed and must itself sit inside
     the chip range (a table where chip < per-unit would mean the parser read
     the wrong columns);
  5. by-value control on pre-fix blob 0a12e292: the same reader finds the
     "measured 4.5-16x" sentence, and its range disagrees with the derived one;
  6. mutation control: a perturbed lower bound in the live text is caught.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
POW_SPEC = REPO_ROOT / "docs" / "POW_SPEC.md"
COMPARISON = REPO_ROOT / "docs" / "MQ_POW_COMPARISON.md"
DRAFT = REPO_ROOT / "docs" / "MQ_POW_SPEC_DRAFT.md"

PRE_FIX_DRAFT_BLOB = "0a12e292e8aa040785d3f85f675397816704dd61"

MINUS = "\u2212"
TIMES = "\u00d7"
EN_DASH = "\u2013"


def _blob(sha: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", sha],
        capture_output=True,
    )
    assert out.returncode == 0, "git cat-file blob %s failed: %s" % (
        sha,
        out.stderr.decode(errors="replace"),
    )
    return out.stdout.decode("utf-8", errors="replace")


def _spec_rows(text: str):
    """(per_unit, chip) floats from the §6 table rows, in table order."""
    rows = re.findall(
        r"\|\s*\d+\s*\|\s*SM\s*([0-9.]+)" + TIMES + r"\s*\|\s*\*{0,2}([0-9.]+)"
        + TIMES,
        text,
    )
    return [(float(a), float(b)) for a, b in rows]


def _derived_chip_range(text: str):
    rows = _spec_rows(text)
    assert rows, "POW_SPEC §6 table could not be parsed at all (parser broken?)"
    chips = [c for _, c in rows]
    return (min(chips), max(chips))


def _comparison_range(text: str):
    m = re.search(r"Projection is ([0-9.]+)-([0-9.]+)" + TIMES, text)
    return (float(m.group(1)), float(m.group(2))) if m else None


def _draft_range(text: str):
    m = re.search(
        r"Chitin's (?:measured|projected) ([0-9.]+)[-\u2013]([0-9.]+)" + TIMES,
        text,
    )
    return (float(m.group(1)), float(m.group(2))) if m else None


def _draft_says_measured(text: str):
    m = re.search(r"Chitin's measured ([0-9.]+)[-\u2013]([0-9.]+)" + TIMES, text)
    return (float(m.group(1)), float(m.group(2))) if m else None


def test_the_draft_cites_the_chip_range_the_spec_table_derives():
    want = _derived_chip_range(POW_SPEC.read_text(encoding="utf-8"))
    got = _draft_range(DRAFT.read_text(encoding="utf-8"))
    assert got is not None, "MQ_POW_SPEC_DRAFT.md no longer states a Chitin range"
    assert got == want, "draft cites %s, POW_SPEC §6 derives %s" % (got, want)


def test_the_comparison_doc_states_the_same_range():
    want = _derived_chip_range(POW_SPEC.read_text(encoding="utf-8"))
    got = _comparison_range(COMPARISON.read_text(encoding="utf-8"))
    assert got == want, "MQ_POW_COMPARISON states %s, §6 derives %s" % (got, want)


def test_the_draft_does_not_call_the_projection_measured():
    text = DRAFT.read_text(encoding="utf-8")
    assert _draft_says_measured(text) is None, (
        "draft still says 'Chitin's measured %s' -- POW_SPEC §6 refuses the word "
        "for a per-unit extrapolation" % (_draft_says_measured(text),)
    )
    assert "4.5" + EN_DASH not in text and "4.5-" not in text, (
        "draft still prints the 4.5 lower bound that names no measurement"
    )


def test_the_parser_reads_chip_column_above_per_unit_column():
    rows = _spec_rows(POW_SPEC.read_text(encoding="utf-8"))
    assert len(rows) >= 2, "§6 table has %d row(s); expected at least two" % len(rows)
    for per_unit, chip in rows:
        assert chip > per_unit, (
            "row parses chip %s < per-unit %s -- columns swapped or parser broken"
            % (chip, per_unit)
        )


def test_by_value_control_the_pre_fix_blob_carries_the_wrong_claim():
    pre = _blob(PRE_FIX_DRAFT_BLOB)
    got = _draft_says_measured(pre)
    assert got is not None, "pre-fix blob no longer carries 'measured ...' (wrong blob?)"
    live_pre = _draft_range(pre)
    want = _derived_chip_range(POW_SPEC.read_text(encoding="utf-8"))
    assert live_pre != want, (
        "the pre-fix range %s equals the derived %s; this control would be vacuous"
        % (live_pre, want)
    )


def test_mutation_a_perturbed_lower_bound_is_caught():
    text = DRAFT.read_text(encoding="utf-8")
    want = _derived_chip_range(POW_SPEC.read_text(encoding="utf-8"))
    lowered = text.replace("7.9" + EN_DASH + "16.3" + TIMES, "6.9" + EN_DASH + "16.3" + TIMES)
    assert lowered != text, "mutation anchor not found; the test is not exercising it"
    assert _draft_range(lowered) != want
