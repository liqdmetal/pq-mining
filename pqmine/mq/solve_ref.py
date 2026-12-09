"""Fast exhaustive search / FES solver for square MQ over GF(2).

Implements Gray-code enumeration with incremental evaluation:
  - Each step flips exactly one bit of x
  - The system value is updated by XOR with a precomputed delta
  - Delta for variable i = linear_i XOR sum_j(quad_ij * x_j) mod 2

This is O(n * 2^n) bit operations total, with each step being simple
bit operations. Much faster than full re-evaluation per candidate.

Also includes a slow brute-force reference for correctness checks.
"""

from __future__ import annotations

from .instance import MQSystem, derive_system


def _build_linear_and_full_quad(sys: MQSystem) -> tuple[list[int], list[int]]:
    """Extract linear coefficients and full per-variable quadratic masks.

    Returns:
      linear[k] = bitmask of n linear coefficients for polynomial k (bits 0..n-1)
      full_quad[i] = n-bit mask: bit j set iff monomial x_i*x_j has coeff 1 in *any* polynomial? No —
        full_quad[k][i] = n-bit mask of all j ≠ i where x_i*x_j is in p_k (symmetric)
    """
    n = sys.n
    linear = []
    full_quad = []  # full_quad[k][i] = bitmask of all partners of variable i in poly k

    for k, poly in enumerate(sys.polynomials):
        rest = poly >> 1
        lin_mask = rest & ((1 << n) - 1)
        linear.append(lin_mask)

        # Build full symmetric quadratic mask per variable
        quad_bits = rest >> n
        row_masks = [0] * n  # row_masks[i] = j > i partners
        qidx = 0
        for i in range(n):
            mask = 0
            for j in range(i + 1, n):
                if (quad_bits >> qidx) & 1:
                    mask |= (1 << j)
                qidx += 1
            row_masks[i] = mask

        # Make it symmetric: full_quad[i] includes both j<i and j>i
        full_mask = [0] * n
        for i in range(n):
            full_mask[i] = row_masks[i]  # j > i
            for j in range(i):  # j < i: check row_masks[j] for bit i
                if row_masks[j] & (1 << i):
                    full_mask[i] |= (1 << j)
        full_quad.append(full_mask)

    return linear, full_quad


def fes_solve(sys: MQSystem) -> list[int]:
    """Fast Exhaustive Search using Gray-code enumeration.

    Returns all solutions x (as n-bit ints) in ascending order.
    Much faster than brute_force for n >= 12.
    """
    n = sys.n
    if n > 40:
        raise ValueError(f"FES: n={n} too large for exhaustive search")

    linear, full_quad = _build_linear_and_full_quad(sys)

    # current value of all n polynomials at x (n-bit int)
    # bit k = p_k(x)
    current = 0
    for k in range(n):
        if sys.polynomials[k] & 1:  # constant term
            current |= (1 << k)

    solutions = []
    if current == 0:
        solutions.append(0)

    # Precompute per-variable linear contribution as n-bit result mask:
    # lin_flip[i] has bit k set iff linear term x_i has coeff 1 in p_k
    lin_flip = [0] * n
    for i in range(n):
        mask = 0
        for k in range(n):
            if (linear[k] >> i) & 1:
                mask |= (1 << k)
        lin_flip[i] = mask

    # Precompute per-(i,k) full quadratic mask for fast delta computation.
    # For flipping variable i, the quadratic contribution to p_k is
    #   parity of (full_quad[k][i] & x_current)
    # which is popcount(full_quad[k][i] & x_current) & 1

    x = 0
    total = 1 << n
    for step in range(1, total):
        # Find the bit that flipped from step-1 to step: it's the LSB of step
        i = (step & -step).bit_length() - 1
        x ^= (1 << i)

        # Compute delta for flipping bit i
        # delta_k = lin_flip[i]_k XOR popcount(full_quad[k][i] & x) & 1
        delta = lin_flip[i]
        for k in range(n):
            if bin(full_quad[k][i] & x).count("1") & 1:
                delta ^= (1 << k)

        current ^= delta

        if current == 0:
            solutions.append(x)

    return sorted(solutions)


def fes_count(sys: MQSystem) -> int:
    """Count solutions using FES (faster than building a list)."""
    n = sys.n
    if n > 40:
        raise ValueError(f"FES: n={n} too large")

    linear, full_quad = _build_linear_and_full_quad(sys)

    current = 0
    for k in range(n):
        if sys.polynomials[k] & 1:
            current |= (1 << k)

    count = 1 if current == 0 else 0

    lin_flip = [0] * n
    for i in range(n):
        mask = 0
        for k in range(n):
            if (linear[k] >> i) & 1:
                mask |= (1 << k)
        lin_flip[i] = mask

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
        if current == 0:
            count += 1

    return count


def solve_bruteforce(header: bytes, nonce: int, n: int) -> list[int]:
    """Return all solutions x (as n-bit ints) — uses fast FES.

    Backward-compatible name; the implementation is FES under the hood.
    For n <= 10, uses simple evaluation as a double-check.
    """
    system = derive_system(header, nonce, n)
    if n <= 10:
        return solve_system_bruteforce_simple(system)
    return fes_solve(system)


def solve_system_bruteforce_simple(system: MQSystem) -> list[int]:
    """Pure brute force (full evaluation per x) — reference oracle."""
    n = system.n
    if n > 20:
        raise ValueError(f"simple brute force too slow for n={n}; use FES")
    solutions = []
    for x in range(1 << n):
        if system.evaluate(x) == 0:
            solutions.append(x)
    return solutions


def count_solutions_bruteforce(system: MQSystem) -> int:
    """Count via FES (fast)."""
    return fes_count(system)
