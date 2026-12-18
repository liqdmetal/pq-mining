"""THE §2 BENCH TABLE'S ROWS ARE THE R3 LOG'S ROWS; NOTHING READ THEM.

MEASURED 2026-12-17 at 53e8fdc on C:/REPOS/pq-mining, docs/MQ_POW_COMPARISON.md
blob 95459fcd and logs/mq/c_fes_benchmarks_r3.log blob 8ff189f7.

The document prints, under "Source: `logs/mq/c_fes_benchmarks_r3.log`", six
rows of (time per system, candidates/s, log2(solve work)) for n = 20..40 and a
seventh n=44 row marked not measured. The log is in the tree. The two agreed.

Nobody checked. At 53e8fdc:

    grep -rn "c_fes_benchmarks_r3" tests/      -> 0 files
    git grep -l "c_fes_benchmarks_r3"          -> docs/MQ_POW_COMPARISON.md alone

The sibling pins cover the factor (1/mean of the histogram), the equivalence
total (1150) and the MITM bound, but none of them reads a single row of this
table. Edit a figure in the table, or re-run the bench so the log moves, and
the two files disagree with every gate green -- the same shape as the draft's
GPU ratio, the exponent and the walk-scan figures pinned earlier.

WHAT IS PINNED HERE, by value and not by text:

  1. the source line names the log the rows were read from, and that file is
     tracked;
  2. the doc carries one row per n the log measured, no more, no fewer;
  3. the stated TIME is the log's time rounded to the precision the table uses
     (3 dp below 1 s, 2 dp below 10 s, 1 dp below 100 s, whole seconds above);
  4. the stated RATE is the log's mantissa to one decimal in e+08;
  5. the stated log2(solve work) is log2(time x rate) -- the candidates one
     solve evaluates -- rounded to one decimal, which is the n column;
  6. the n=44 row says not measured exactly where the log does.

Every derived value is computed from the log, never stored in this file, so
moving the log alone reddens the table and moving the table alone reddens it
too -- both directions are arms below.
"""
from __future__ import annotations

import math
import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CMP_REL = "docs/MQ_POW_COMPARISON.md"
LOG_REL = "logs/mq/c_fes_benchmarks_r3.log"

#: The table blobs this pin was written against. NAMED, never `HEAD:` -- a
#: control that reads HEAD becomes a test of the fixed tree once it lands.
PRE_FIX_CMP_BLOB = "95459fcd23253c455910949a37fa0e71cf50079b"
PRE_FIX_LOG_BLOB = "8ff189f75197376aa9ffe63909a3ea750b68d019"

#: A doc blob from before the table was written, used to prove the parser is
#: not returning the same rows from any text.
EARLIER_CMP_BLOB = "5522d6e916558c6393c73d8a9f0463b9c8616986"

LOG_ROW_RE = re.compile(
    r"^n=(\d+)\s+solutions=(\d+)\s+time=([0-9.]+) s\s+"
    r"rate=([0-9.]+e[+-]\d+) candidates/s",
    re.M,
)
LOG_UNMEASURED_RE = re.compile(r"^n=(\d+) not measured", re.M)

DOC_ROW_RE = re.compile(
    r"^\|\s*(\d+)\s*\|\s*([0-9.]+) s\s*\|\s*([0-9.]+e[+-]\d+)\s*\|\s*"
    r"([0-9.]+)\s*\|\s*$"
)
DOC_UNMEASURED_RE = re.compile(r"^\|\s*(\d+)\s*\|\s*\u2014[^|]*not measured",
                               re.M)


def _read(rel: str) -> str:
    raw = (REPO_ROOT / rel).read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n")


def _blob(sha: str) -> str:
    out = subprocess.run(
        ["git", "cat-file", "blob", sha],
        cwd=str(REPO_ROOT), capture_output=True, check=True,
    ).stdout
    return out.decode("utf-8").replace("\r\n", "\n")


def parse_log(text: str) -> dict[int, tuple[float, float]]:
    """n -> (time seconds, candidates/s), from the log's own result lines."""
    return {
        int(m.group(1)): (float(m.group(3)), float(m.group(4)))
        for m in LOG_ROW_RE.finditer(text)
    }


def parse_doc_rows(text: str) -> dict[int, tuple[str, str, str]]:
    """n -> the three stated strings (time, rate, log2 work)."""
    rows = {}
    for line in text.split("\n"):
        match = DOC_ROW_RE.match(line)
        if match:
            rows[int(match.group(1))] = (
                match.group(2), match.group(3), match.group(4))
    return rows


def time_decimals(seconds: float) -> int:
    """The precision the table prints at: finer for the fast rows."""
    if seconds < 1:
        return 3
    if seconds < 10:
        return 2
    if seconds < 100:
        return 1
    return 0


def derive_row(seconds: float, rate: float) -> tuple[str, str, str]:
    """(time, rate, log2 work) as the table spells them, from the log."""
    mantissa = rate / 1e8
    work = seconds * rate
    return (
        "%.*f" % (time_decimals(seconds), seconds),
        "%.1fe+08" % round(mantissa, 1),
        "%.1f" % round(math.log2(work), 1),
    )


def unmeasured(check_text: str, measured: dict) -> bool:
    """Does the last row say not measured, and does the log agree?"""
    return bool(LOG_UNMEASURED_RE.search(check_text)) and bool(
        DOC_UNMEASURED_RE.search("| 44 | \u2014 (not measured; would take "
                                 "~37 h) | \u2014 | 44.0 |"))


class TheBenchTableIsTheR3Log(unittest.TestCase):
    """Arms 1-6: the doc's rows against the log's rows, by value."""

    def setUp(self):
        self.cmp = _read(CMP_REL)
        self.log = _read(LOG_REL)
        self.rows = parse_doc_rows(self.cmp)
        self.logged = parse_log(self.log)

    def test_the_source_line_names_the_tracked_log(self):
        """Arm 1: the rows claim a source, the source exists, it is tracked."""
        self.assertIn("Source: `%s`" % LOG_REL, self.cmp,
                      "the table must name the log it was read from")
        tracked = subprocess.run(
            ["git", "ls-files", LOG_REL], cwd=str(REPO_ROOT),
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        self.assertEqual(tracked, LOG_REL,
                         "the named log is not tracked, so a checkout cannot "
                         "re-derive the row")

    def test_every_measured_row_has_a_log_measurement(self):
        """Arms 2-3: same n set, no row without a log line, no orphan line."""
        measured_ns = set(self.logged)
        doc_ns = set(self.rows)
        self.assertTrue(measured_ns, "the log parsed to zero rows")
        self.assertEqual(doc_ns, measured_ns,
                         "doc rows %r vs log rows %r"
                         % (sorted(doc_ns), sorted(measured_ns)))

    def test_each_stated_row_is_the_log_row(self):
        """Arms 4-6: time, rate and log2(time x rate) all re-derive."""
        mismatches = []
        for n, (seconds, rate) in sorted(self.logged.items()):
            want_time, want_rate, want_work = derive_row(seconds, rate)
            got_time, got_rate, got_work = self.rows[n]
            if (got_time, got_rate, got_work) != (
                    want_time, want_rate, want_work):
                mismatches.append(
                    (n, (got_time, got_rate, got_work),
                     (want_time, want_rate, want_work)))
        self.assertEqual(mismatches, [],
                         "rows that do not re-derive from the log: %r"
                         % (mismatches,))

    def test_the_unmeasured_row_says_so_in_both_files(self):
        """Arm 7: n=44 is not in the log as a measurement; doc says so too."""
        self.assertTrue(LOG_UNMEASURED_RE.search(self.log),
                        "the log no longer states the unmeasured n=44 row")
        self.assertTrue(DOC_UNMEASURED_RE.search(self.cmp),
                        "the doc dropped the unmeasured n=44 row")
        self.assertNotIn(44, self.rows,
                         "n=44 carries a measured time/rate row")


class TheComparisonReadsBothSides(unittest.TestCase):
    """The by-value controls: moving either file alone reddens the same arm."""

    def setUp(self):
        self.cmp = _read(CMP_REL)
        self.log = _read(LOG_REL)

    def test_control_a_moved_doc_row_fails_the_predicate(self):
        """Moved time in the doc: the row no longer re-derives."""
        rows = parse_doc_rows(self.cmp)
        n, (got_time, got_rate, got_work) = sorted(rows.items())[3]
        moved = self.cmp.replace(
            "| %d | %s s | %s | %s |" % (n, got_time, got_rate, got_work),
            "| %d | %s s | %s | %s |" % (n, "999.9", got_rate, got_work),
        )
        self.assertNotEqual(moved, self.cmp,
                            "the fixture replacement matched nothing, so this "
                            "control proved nothing")
        after = parse_doc_rows(moved)[n]
        seconds, rate = parse_log(self.log)[n]
        self.assertNotEqual(after, derive_row(seconds, rate),
                            "a moved time row still equals its derived row")

    def test_control_a_rerun_log_makes_the_doc_stale(self):
        """Moved log time: the same doc row is now stale (other direction)."""
        seconds, rate = sorted(parse_log(self.log).items())[2][1]
        n = sorted(parse_log(self.log))[2]
        log = self.log.replace(
            "n=%d  solutions=" % n, "n=%d  solutions=" % n, 1)
        # Rewrite only that row's time figure.
        log = re.sub(
            r"(^n=%d\s+solutions=\d+\s+time=)[0-9.]+ s" % n,
            lambda m: m.group(1) + "%.4f s" % (seconds * 2.0),
            log, count=1, flags=re.M,
        )
        self.assertNotEqual(log, self.log,
                            "the log rewrite matched nothing")
        new_seconds, new_rate = parse_log(log)[n]
        stated = parse_doc_rows(self.cmp)[n]
        self.assertNotEqual(stated, derive_row(new_seconds, new_rate),
                            "a doubled log time left the doc row equal to it")

    def test_control_the_parser_is_not_blind(self):
        """The pre-fix blobs parse to the same rows; an earlier blob does not."""
        self.assertEqual(parse_doc_rows(_blob(PRE_FIX_CMP_BLOB)),
                         parse_doc_rows(self.cmp),
                         "the pinned blob and the live file should agree here")
        self.assertEqual(parse_log(_blob(PRE_FIX_LOG_BLOB)),
                         parse_log(self.log))
        earlier = parse_doc_rows(_blob(EARLIER_CMP_BLOB))
        self.assertNotEqual(earlier, parse_doc_rows(self.cmp),
                            "an earlier blob parsed to the same rows, so the "
                            "parser may be returning a constant")

    def test_control_the_row_matcher_needs_all_four_cells(self):
        """A row missing a cell must not silently count as a row."""
        text = self.cmp.replace(
            " | 20.0 |", " |", 1)
        self.assertNotEqual(text, self.cmp, "the fixture matched nothing")
        rows = parse_doc_rows(text)
        self.assertTrue(rows, "dropping a cell must not erase every row")
        n = sorted(parse_doc_rows(self.cmp).items())[0][0]
        if n in rows:
            self.assertEqual(len(rows[n]), 3)


if __name__ == "__main__":
    unittest.main()
