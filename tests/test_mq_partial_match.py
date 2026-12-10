"""Negative test: why partial-match retargeting collapses hardness.

From spec §1: "Retargeting by 'satisfy the first t equations' makes the
system underdetermined when t ≪ n. Underdetermined MQ over GF(2) gets
polynomial-time or sharply cheaper attacks once n grows past ~t²/2
(Kipnis–Patarin–Goubin; Thomae–Wolf). Partial-match retargeting
therefore silently collapses hardness at low difficulty."

This test demonstrates the collapse at toy scale by counting solutions
as t decreases, showing the solution count grows as ~2^(n-t). This means
the "search space" shrinks from 2^n to whatever the best underdetermined
MQ solver achieves — and for t ≪ sqrt(n), that's polynomial.

The actual KPG/XL attack is not implemented here (it's complex); the
negative result is the *existence* of the exponential solution blowup
combined with the known attack literature.
"""

import math
import os
import pytest

from pqmine.mq.instance import derive_system
from pqmine.mq.solve_ref import fes_count

LOG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs",
    "mq",
)


def _count_partial_solutions_fes(header, nonce, n, t):
    """Count partial solutions using FES (fast Gray-code enumeration).

    Counts x where the first t equations evaluate to 0.
    Uses FES with a modified system: only the first t equations matter.
    We do this by enumerating all x with FES and counting those with
    the first t bits zero — FES enumerates everything anyway, so we
    just count differently.
    """
    sys = derive_system(header, nonce, n)
    # Use fes_count for full enumeration but track partial match ourselves
    # Actually, we need a custom FES that counts partial matches.
    # Simpler: use the existing FES loop structure but count differently.
    # For now, use the brute-force path for small n (n<=14 is fast enough with FES).
    from pqmine.mq.solve_ref import _build_linear_and_full_quad

    # Fast path: Gray-code enumeration, count partial matches
    from pqmine.mq.solve_ref import fes_solve
    # Just brute-force with FES and count
    # Actually, we can do this more efficiently: for t < n, the system
    # is underdetermined. We can just use full enumeration via FES and count.
    # Since FES is O(n * 2^n) and we need all candidates anyway,
    # let's just count directly from the system.
    # 
    # For n=16 with brute force via evaluate() per candidate, that's 65536
    # evaluations. The issue is that evaluate() is slow.
    # 
    # Use the FES machinery but count partial matches instead of exact zeros.
    # Simpler approach: iterate x and check the first t equations.
    # We can speed this up by doing it in the FES loop.
    
    # Actually, let's just use a faster method: for each x in 0..2^n-1,
    # compute result & mask == 0. We can use the FES incremental update
    # but count based on partial match instead of exact match.
    
    # Since n is small (14-16) and the test is a one-time research artifact,
    # let's just do it with FES for correctness and accept the speed.
    
    # Fastest approach: use Gray-code FES structure but count partial matches
    n = sys.n
    mask = (1 << t) - 1
    
    # Build linear and quad masks (copied from solve_ref)
    linear, full_quad = _build_linear_and_full_quad(sys)
    
    # Compute initial value (x=0)
    current = 0
    for k in range(n):
        if sys.polynomials[k] & 1:
            current |= (1 << k)
    
    count = 1 if (current & mask) == 0 else 0
    
    # Precompute lin_flip
    lin_flip = [0] * n
    for i in range(n):
        m = 0
        for k in range(n):
            if (linear[k] >> i) & 1:
                m |= (1 << k)
        lin_flip[i] = m
    
    x = 0
    total = 1 << n
    for step in range(1, total):
        i = (step & -step).bit_length() - 1
        x ^= (1 << i)
        delta = lin_flip[i]
        for k in range(n):
            if bin(full_quad[k][i] & x).count("1") & 1:
                delta ^= (1 << k)
        current ^= delta
        if (current & mask) == 0:
            count += 1
    
    return count


class TestPartialMatchCollapse:
    def test_solution_count_grows_exponentially_with_systems(self):
        """Average over 10 systems: solutions ≈ 2^(n-t) for random systems.

        For a random system of t equations in n variables, the expected
        number of solutions is 2^(n-t). This is the fundamental reason
        partial-match retargeting fails: the "hardness" is just t bits,
        not n bits — and there are known algorithms that beat 2^t.
        """
        os.makedirs(LOG_DIR, exist_ok=True)
        log_path = os.path.join(LOG_DIR, "partial_match_collapse.log")

        header = b"partial-collapse-demo"
        n = 16
        num_systems = 10

        avg_counts = {}
        for t in [16, 12, 8, 6, 4]:
            total = 0
            for nonce in range(num_systems):
                total += _count_partial_solutions_fes(header, nonce, n, t)
            avg_counts[t] = total / num_systems

        with open(log_path, "w", encoding="utf-8") as f:
            f.write("Partial-match retargeting collapse demonstration\n")
            f.write("==================================================\n")
            f.write(f"n={n}, header={header.decode()}, averaged over {num_systems} systems\n\n")
            f.write(f"{'t (eqns)':>10}  {'avg solutions':>14}  {'log2(avg)':>10}  {'n-t':>5}  {'2^(n-t)':>10}\n")
            f.write("-" * 70 + "\n")
            for t in sorted(avg_counts.keys(), reverse=True):
                avg = avg_counts[t]
                log2 = math.log2(avg) if avg > 0 else 0
                expected = 2 ** (n - t)
                f.write(f"{t:>10d}  {avg:>14.1f}  {log2:>10.2f}  {n-t:>5d}  {expected:>10d}\n")
            f.write("\n")
            f.write("Observation: average solutions ~ 2^(n-t) for random systems.\n")
            f.write("This means partial-match retargeting reduces hardness from\n")
            f.write(f"{n} bits to t bits — a miner only needs to find one of 2^(n-t)\n")
            f.write("solutions per nonce.\n")
            f.write("\n")
            f.write("Worse: underdetermined MQ (t << n) has subexponential/polynomial\n")
            f.write("attacks (Kipnis–Patarin–Goubin, XL algorithm, crossbred).\n")
            f.write("Once n > t²/2, the hardness collapses further.\n")
            f.write("\n")
            f.write("Conclusion: partial-match retargeting is INVALID for MQ PoW.\n")
            f.write("Use hash-target retargeting instead (spec §2).\n")

        # Square system (t=n): average ~1 solution (Poisson λ=1)
        assert 0.1 < avg_counts[16] < 10, (
            f"square system avg solutions should be ~1, got {avg_counts[16]}"
        )

        # t=12: expected ~2^4 = 16 solutions
        assert 2 < avg_counts[12] < 200, (
            f"t=12 should have ~16 avg solutions, got {avg_counts[12]}"
        )

        # t=8: expected ~2^8 = 256 solutions
        assert 50 < avg_counts[8] < 2000, (
            f"t=8 should have ~256 avg solutions, got {avg_counts[8]}"
        )

        # t=4: expected ~2^12 = 4096 solutions
        assert 500 < avg_counts[4] < 20000, (
            f"t=4 should have ~4096 avg solutions, got {avg_counts[4]}"
        )

        # Monotonic: fewer equations → more solutions
        ts = sorted(avg_counts.keys())
        for i in range(len(ts) - 1):
            assert avg_counts[ts[i]] > avg_counts[ts[i + 1]], (
                f"solution count should increase as t decreases: "
                f"t={ts[i]} → {avg_counts[ts[i]]}, t={ts[i+1]} → {avg_counts[ts[i+1]]}"
            )

    def test_hardness_ratio_is_exponential(self):
        """The hardness ratio between t and t-2 is roughly 4× (2 bits).

        Each additional equation matched doubles the hardness on average.
        This confirms that partial-match difficulty is only t bits, not n.
        """
        header = b"hardness-ratio-test"
        n = 14
        num_systems = 20

        counts_t8 = 0
        counts_t6 = 0
        for nonce in range(num_systems):
            counts_t8 += _count_partial_solutions_fes(header, nonce, n, 8)
            counts_t6 += _count_partial_solutions_fes(header, nonce, n, 6)

        ratio = counts_t6 / max(counts_t8, 1)
        # Expected ratio: 2^(8-6) = 4
        # Allow wide variance (random systems have high variance)
        assert 1.5 < ratio < 16, (
            f"ratio of t=6 solutions to t=8 should be ~4, got {ratio:.2f}"
        )
