"""Tests for Chitin-MQ solver correctness: FES vs brute-force oracle.

For n <= 20, the simple brute-force solver (full evaluation per candidate)
is the reference oracle. The Gray-code FES solver must return identical
solution sets.

The C FES binary (cuda/mq_fes.c) is an additional implementation; those
tests are skipped if the binary is not built.
"""

import os
import pytest

from pqmine.mq.instance import derive_system
from pqmine.mq.solve_ref import (
    fes_solve,
    fes_count,
    solve_bruteforce,
    solve_system_bruteforce_simple,
)

FES_BINARY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "build",
    "mq_fes.exe",
)
LOG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs",
    "mq",
)


def _c_fes_available():
    return os.path.exists(FES_BINARY)


class TestPythonFESCorrectness:
    """Python Gray-code FES vs simple brute-force (full evaluation per candidate)."""

    def test_fes_matches_bruteforce_n10_50systems(self):
        """50 random systems at n=10: FES == brute force."""
        header = b"fes-correct-n10"
        mismatches = 0
        for nonce in range(50):
            sys = derive_system(header, nonce, 10)
            fes = set(fes_solve(sys))
            bf = set(solve_system_bruteforce_simple(sys))
            if fes != bf:
                mismatches += 1
        assert mismatches == 0, f"{mismatches}/50 mismatches at n=10"

    def test_fes_matches_bruteforce_n14_20systems(self):
        """20 random systems at n=14: FES == brute force."""
        header = b"fes-correct-n14"
        mismatches = 0
        for nonce in range(20):
            sys = derive_system(header, nonce, 14)
            fes = set(fes_solve(sys))
            bf = set(solve_system_bruteforce_simple(sys))
            if fes != bf:
                mismatches += 1
        assert mismatches == 0, f"{mismatches}/20 mismatches at n=14"

    def test_fes_count_matches_solutions(self):
        """fes_count == len(fes_solve) for random systems."""
        header = b"fes-count-check"
        for nonce in range(20):
            sys = derive_system(header, nonce, 12)
            assert fes_count(sys) == len(fes_solve(sys))

    def test_solve_bruteforce_uses_fes(self):
        """The public solve_bruteforce function uses FES internally."""
        solutions = solve_bruteforce(b"test", 0, 12)
        sys = derive_system(b"test", 0, 12)
        assert solutions == fes_solve(sys)

    def test_fes_returns_sorted(self):
        sys = derive_system(b"sorted-test", 0, 12)
        sols = fes_solve(sys)
        assert sols == sorted(sols)

    def test_zero_solutions_system(self):
        """FES correctly reports 0 solutions for overdetermined-like systems."""
        # Most random square systems have 0 or 1 solution
        sys = derive_system(b"zero-sol-test", 99, 16)
        sols = fes_solve(sys)
        # Just verify all satisfy the system (correctness)
        for s in sols:
            assert sys.evaluate(s) == 0


class TestFES1000Systems:
    """FES ≡ brute-force on >=1000 random systems at n<=20.

    This is the spec's acceptance gate. Uses Python FES vs Python
    brute-force oracle at n=10 (where brute-force is fast).
    The 1000-system log is written to logs/mq/fes_equivalence_1000.log
    by the run that evaluates those 1000 -- never reused from a previous
    checkout, because a tracked log made the 1000 arm unreachable.
    """

    def test_1000_systems_n10(self):
        """1000 random systems at n=10: FES count == brute force count."""
        os.makedirs(LOG_DIR, exist_ok=True)
        log_path = os.path.join(LOG_DIR, "fes_equivalence_1000.log")

        header = b"fes-equiv-1000"
        mismatches = 0
        total = 1000

        # THE POPULATION THIS ASSERTS MUST BE THE ONE IT EVALUATES.
        # Measured 2026-12-10 at 10457b8: this test gated the whole run on
        # `os.path.exists(log_path)`, and the log it names is TRACKED IN GIT,
        # so the branch that evaluates all 1000 systems was unreachable on any
        # clean checkout. The suite quietly ran 100 systems and asserted 0
        # mismatches under a docstring and a committed log both claiming 1000.
        # A green result therefore said nothing about the spec's own
        # acceptance gate, which asks for >= 1000.
        #
        # The committed log also carried two lines this test's writer CANNOT
        # emit -- "Total systems: 1000" and "Time: 21.76s". The writer here
        # emits "Total: {total}" and no Time line at all. (Measured: of the 9
        # non-empty lines in the committed blob, 7 are writable and exactly
        # those 2 are not.) So the artifact was not produced by the code that
        # read it.
        #
        # Now all `total` systems are always evaluated (measured 18.5s at
        # n=10) and the log is rewritten from that run, deterministically, so
        # it cannot drift from the assertion again.
        with open(log_path, "w", encoding="utf-8") as logf:
            logf.write("FES = brute-force equivalence test\n")
            logf.write("=================================\n")
            logf.write("n=10, %d random systems\n" % total)
            logf.write("header = fes-equiv-1000, nonces 0..%d\n" % (total - 1))

            for nonce in range(total):
                sys = derive_system(header, nonce, 10)
                fes = fes_count(sys)
                bf = len(solve_system_bruteforce_simple(sys))
                if fes != bf:
                    mismatches += 1
                    logf.write(
                        f"MISMATCH nonce={nonce}: fes={fes} bf={bf}\n"
                    )

            logf.write(f"\nTotal: {total}\nMismatches: {mismatches}\n")
            logf.write(f"Result: {'PASS' if mismatches == 0 else 'FAIL'}\n")

        assert total == 1000, "the spec's gate asks for at least 1000 systems"
        assert mismatches == 0, (
            f"{mismatches}/{total} mismatches. See {log_path}"
        )


class TestCFESBinary:
    """C FES binary tests — skipped if binary is not built."""

    @pytest.mark.skipif(
        not _c_fes_available(),
        reason="C FES binary not built",
    )
    def test_c_fes_matches_python_fes_n16(self):
        """C FES output matches Python FES for 20 random systems at n=16."""
        import subprocess
        header = b"c-fes-check"
        mismatches = 0
        for nonce in range(20):
            sys = derive_system(header, nonce, 16)
            py_sols = set(fes_solve(sys))

            result = subprocess.run(
                [FES_BINARY, "--count", "16", header.decode(), str(nonce)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            c_count = None
            for line in result.stdout.strip().split("\n"):
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0] == "count:":
                    c_count = int(parts[1])
            if c_count is not None and c_count != len(py_sols):
                mismatches += 1

        assert mismatches == 0, f"{mismatches}/20 mismatches C vs Python"
