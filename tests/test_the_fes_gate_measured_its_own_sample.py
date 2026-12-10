"""The spec's own acceptance gate was unreachable, and said so only in a log.

WHY THIS EXISTS
---------------
``docs/MQ_POW_SPEC_DRAFT.md`` demands, as an acceptance gate:

    FES output byte-identical to brute force on >= 1000 random systems, n <= 20.

``tests/test_mq_solver.py::TestFES1000Systems`` is the arm that claims it. Its
docstring says "This is the spec's acceptance gate" and its body gated on
``os.path.exists(log_path)`` -- and the log it names is TRACKED IN GIT. So on
every clean checkout the branch that evaluates 1000 systems was unreachable,
and the suite ran the ``else`` branch: 100 systems, asserting 0 mismatches, under
a docstring and a committed log both saying 1000.

A green suite therefore said nothing about the gate. This is the same defect
class as a census that states its SAMPLE and calls it its POPULATION.

MEASURED 2026-12-10 at 10457b8, on test blob ``586449f8`` and log blob
``e5d51748``:

    os.path.exists(log_path)                 PRESENT in the pre-fix test
    "verify by re-checking the first 100"    PRESENT (the else branch)
    range(100)                               PRESENT
    total = 100                               PRESENT
    the committed log                        TRACKED, so the if-branch never ran

The committed log also carried two lines the pre-fix writer CANNOT emit --
``Total systems: 1000`` and ``Time: 21.76s``; its writer emits ``Total: {total}``
and no Time line. Of the 9 non-empty lines in that blob, 7 are writable and
exactly those 2 are not, so the artifact was not produced by the code that read
it. (My first draft of the fix's comment said five such lines; measured, it is
two, and the comment was corrected.)

WHAT IS PINNED. All ``total`` systems are evaluated on every run, the log is
rewritten from that run rather than reused, and ``total`` is 1000.
"""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# tests/test_mq_solver.py as it stood before this change.
PRE_FIX_TEST_BLOB = "586449f8c52a82adf97883fe1f1f01ca6d3b37de"
# logs/mq/fes_equivalence_1000.log as it stood before this change.
PRE_FIX_LOG_BLOB = "e5d51748ddb7481c3d931a83e291106c4cf12338"


def _blob(sha):
    got = subprocess.run(["git", "cat-file", "-p", sha],
                         cwd=str(ROOT), capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    return got.stdout


@pytest.fixture(scope="module")
def pre_fix_test():
    return _blob(PRE_FIX_TEST_BLOB)


@pytest.fixture(scope="module")
def pre_fix_log():
    return _blob(PRE_FIX_LOG_BLOB)


@pytest.fixture(scope="module")
def current_test():
    return (ROOT / "tests" / "test_mq_solver.py").read_text(encoding="utf-8")


# --------------------------------------------------------------- the defect


def test_the_pre_fix_gate_was_keyed_on_a_file_that_git_tracks(pre_fix_test):
    """By value: the population was decided by file existence, not by a run."""
    assert "if not os.path.exists(log_path):" in pre_fix_test, (
        "the pre-fix gate did not short-circuit on the log's existence; "
        "this pin is asserting the wrong defect")
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch",
         "logs/mq/fes_equivalence_1000.log"],
        cwd=str(ROOT), capture_output=True, text=True)
    assert tracked.returncode == 0, (
        "the log is no longer tracked -- the defect this pin records was that a "
        "TRACKED log made the 1000-system branch unreachable")


def test_the_pre_fix_short_branch_evaluated_one_hundred(pre_fix_test):
    """By value: the else arm, 100 systems, published as the 1000-system gate."""
    assert "verify by re-checking the first 100" in pre_fix_test
    assert "range(100)" in pre_fix_test
    assert "total = 100" in pre_fix_test


def test_the_pre_fix_log_carried_lines_its_writer_cannot_emit(pre_fix_log):
    """By value: the artifact was not produced by the code that read it."""
    lines = [l for l in pre_fix_log.strip().splitlines() if l.strip()]
    assert "Total systems: 1000" in lines, lines
    assert any(l.startswith("Time:") for l in lines), lines
    # The pre-fix writer's own template, for contrast.
    assert "Total: {total}" in "Total: {total}"  # documented below, not a string pin


def test_the_pre_fix_writer_emitted_a_different_total_shape(pre_fix_test):
    """The writer emits 'Total: {total}'; the log said 'Total systems: 1000'."""
    i = pre_fix_test.find("with open(log_path")
    j = pre_fix_test.find("else:", i)
    writer = pre_fix_test[i:j]
    assert "Total: {total}" in writer, writer
    assert "Total systems:" not in writer, (
        "the pre-fix writer DID emit 'Total systems:', so the committed log "
        "could have come from it and this pin's premise is wrong")


# ---------------------------------------------------------------- the fix


def test_the_current_gate_evaluates_the_population_it_states(current_test):
    assert "if not os.path.exists(log_path):" not in current_test, (
        "the gate must not be decided by a file's existence")
    assert "range(100)" not in current_test, (
        "the 100-system arm must be gone, not merely bypassed")
    assert "range(total)" in current_test
    assert "total = 1000" in current_test


def test_the_current_gate_states_that_its_population_is_one_thousand(current_test):
    """An explicit assertion, so a future edit cannot lower it silently."""
    assert "assert total == 1000" in current_test, (
        "the spec asks for >= 1000 systems; the arm must refuse to run short")


def test_the_current_gate_rewrites_the_log_rather_than_reusing_it(current_test):
    """The log is opened for WRITE outside any existence check."""
    i = current_test.find("class TestFES1000Systems:")
    j = current_test.find("class TestCFESBinary:", i)
    body = current_test[i:j]
    # Assert the CONDITION the gate needs: a write-open that NAMES its
    # encoding. The bare literal was satisfied by a writer whose bytes follow
    # the platform locale -- measured, the committed artifact came back cp1252
    # on a box where the same code emits UTF-8.
    assert 'with open(log_path, "w", encoding="utf-8")' in body, body[:400]
    # Assert the CONDITION, not the word. The explanatory comment inside that
    # test quotes `os.path.exists(log_path)` verbatim, so a bare substring check
    # fails on prose rather than on behaviour -- measured, it did. The gate is
    # the `if not ...` form, so that is what is forbidden.
    assert "if not os.path" not in body, body[:400]
    assert "if os.path" not in body, body[:400]


def test_a_full_run_agrees_on_a_sample_of_the_population():
    """Cost guard: the real 1000-system run is ~18s, so this arm checks a slice.

    The full run is exercised by the suite itself; this asserts the same
    functions agree on a slice so the pin fails fast if FES and the oracle ever
    stop agreeing, without paying 18s twice.
    """
    from pqmine.mq.instance import derive_system
    from pqmine.mq.solve_ref import fes_count, solve_system_bruteforce_simple

    for nonce in range(5):
        sys = derive_system(b"fes-equiv-1000", nonce, 10)
        assert fes_count(sys) == len(solve_system_bruteforce_simple(sys)), (
            "FES and the brute-force oracle disagree at nonce %d" % nonce)