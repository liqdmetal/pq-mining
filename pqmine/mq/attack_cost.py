"""Attack cost estimates for square MQ over GF(2).

Symbolic cost table per n. Every formula cites its source. Nothing here is a
security claim: these are reference points for a *comparison* with Chitin.

Attack families covered:
  1. Exhaustive search / Fast Exhaustive Search (FES) — Bouillaguet et al. 2010
  2. Crossbred algorithm (Joux-Vitse 2017) — UNVERIFIED constant
  3. Polynomial method / solving-degree based (Lokshtanov et al. 2017;
     Dinur 2021) — labelled as asymptotic, impractical for n < 200
  4. Grover / quantum query model — 2^(n/2) oracle calls

All costs are in "bit operations" or "oracle calls" as noted; they are
*asymptotic estimates with constant factors dropped* unless explicitly
labelled otherwise. The "honest cost" baseline is the cost of solving one
random system with FES (approx. n * 2^n bit ops for exhaustive, but FES with
Gray-code enumeration drops it to ~2^n bit ops amortized per candidate
with precomputation).

Sources cited in-code:
  [BCC+10] Bouillaguet, Chen, Cheng, Chou, Gefen, Hwang, Shamir,
           Yang. "Fast Exhaustive Search for Polynomial Systems in F2."
           CHES 2010.
  [JV17]   Joux, Vitse. "A crossbred algorithm for solving boolean
           polynomial systems." IACR Cryptol. ePrint Arch. 2017/398.
           (crossbred cost constant in this file is UNVERIFIED — see
           crossbred_cost docstring)
  [LPS17]  Lokshtanov, Paturi, Saurabh, Wahlstrom. "Hardness of
           partially symmetric Boolean CSPs." 2017.
  [Din21]  Dinur. "Improved Algorithms for Solving Polynomial Systems
           over GF(2)." 2021.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List


@dataclass
class AttackCostRow:
    n: int
    # Log2 of the cost (bit operations unless noted). These are *estimates*.
    exhaustive_log2: float       # naive: n * 2^n evals; log2(n) + n
    fes_log2: float              # FES Gray-code: ~2^n + precomputation; ~ n
    crossbred_log2: float        # crossbred Joux-Vitse estimate; UNVERIFIED
    poly_method_log2: float      # polynomial method; asymptotic, labelled
    grover_log2: float           # quantum query model: n/2
    honest_fes_log2: float       # miner cost: same as fes_log2 (solve one system)
    notes: str


def exhaustive_cost(n: int) -> float:
    """Naive exhaustive: evaluate all 2^n candidates.

    Each evaluation is n polynomial evals, each ~n^2 bit ops, so ~n^3 * 2^n.
    log2 = 3*log2(n) + n.
    Source: trivial upper bound.
    """
    return n + 3 * math.log2(max(n, 1))


def fes_cost(n: int) -> float:
    """Fast Exhaustive Search with Gray-code enumeration.

    Bouillaguet et al. show that with Gray-code enumeration and incremental
    evaluation, each step updates the value of all n polynomials in O(n) bit
    ops total (only the monomials containing the flipped bit change).
    Total bit ops ~ (2^n) * n, but with heavy bit-parallelism (64-bit words),
    practical speed is closer to 2^n / word_width * n cycles.
    log2 ~ n + log2(n).
    Source: [BCC+10] Section 3.1 + implementation results.
    """
    return n + math.log2(max(n, 1))


def crossbred_breakeven_constant(n: int) -> float:
    """The largest exponent c for which crossbred (c*n) can beat FES.

    This is the one part of the crossbred comparison that does NOT depend on
    the unverified constant. FES costs log2 ~ n + log2(n) bit ops; crossbred
    is modelled as c*n. Crossbred is faster exactly when

        c*n < n + log2(n)   <=>   c < 1 + log2(n)/n

    so the break-even exponent is 1 + log2(n)/n, which is DECREASING in n and
    tends to 1. Consequence worth stating plainly: for every n in the table,
    crossbred can only beat FES if its exponent is below 1.13 at n=40 and
    approaches 1 as n grows. The uncertainty in the constant is therefore not
    "somewhere near parity" -- an exponent at or above the break-even makes
    crossbred strictly worse than FES, i.e. a non-attack.

    Source: derived here from exhaustive_cost/fes_cost; no external constant.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return 1.0 + math.log2(n) / n


def crossbred_speedup_log2(n: int, c: float = 0.80) -> float:
    """log2 speedup of crossbred over FES for a GIVEN exponent c.

    Exposed so a sensitivity sweep can vary c without editing the module: the
    whole point of the UNVERIFIED label is that the answer must be reported as
    a function of c, not as a single number. Negative results mean crossbred
    is slower than FES at that exponent (see crossbred_breakeven_constant).

    With the module default c=0.80 this reproduces the "speedup vs FES"
    column in docs/MQ_POW_COMPARISON.md section 3.1.
    """
    return fes_cost(n) - c * n


def crossbred_cost(n: int) -> float:
    """Crossbred algorithm (Joux-Vitse) for square MQ over GF(2).

    UNVERIFIED: the constant below is a rough heuristic. Do NOT use this
    number for security claims or as a definitive attack cost.

    What IS verifiable, and is checked by tests/test_mq_attack_cost.py: the
    break-even exponent (crossbred_breakeven_constant) and the direction of
    the sensitivity (crossbred_speedup_log2 is strictly decreasing in c). The
    constant 0.80 itself is a literature question, not a code question; see
    the caveat in docs/MQ_POW_COMPARISON.md section 4.

    Crossbred is a hybrid between Groebner-basis and brute-force: it
    guesses k variables, does linear algebra on the remaining.
    The asymptotic exponent for square systems is reported as less than 1
    by Joux-Vitse, but the exact constant depends on implementation details,
    the number of solutions expected, and the choice of parameters (D, k, d).

    We use a heuristic of 0.80 * n as the dominant exponent. This is NOT
    verified against the original paper's measured timings, and it is NOT
    known to be conservative -- treat it as neutral-to-optimistic.
    For a proper estimate, use the MQEstimator
    (Bellini, Makarim, Sanna, Verbel; mq-estimator.readthedocs.io).

    Source: [JV17] — constant unverified; see note above.
    """
    return 0.80 * n


def poly_method_cost(n: int) -> float:
    """Polynomial-method based algorithms.

    Lokshtanov et al. (2017) and Dinur (2021) give algorithms for solving
    polynomial systems over GF(2) with running time 2^{n * (1 - c)} for
    some constant c < 1. For MQ specifically, the best known is roughly
    2^{0.87n} using the polynomial method (Dinur 2021, Corollary 3.4).

    These are *asymptotic* results — the constant factors are enormous,
    and the algorithms are not competitive for n < 200.
    Source: [LPS17], [Din21].
    """
    # Asymptotic estimate: 2^{0.87 n} — purely theoretical for our n range
    return 0.87 * n


def grover_cost(n: int) -> float:
    """Grover search on a quantum computer.

    Number of oracle calls: 2^{n/2}. Each oracle call evaluates all n
    polynomials, so gate count is more, but the query complexity is 2^{n/2}.
    This is a *query model* result, not a gate count.
    Source: Grover 1996 (standard result).
    """
    return n / 2.0


def honest_cost(n: int) -> float:
    """Honest miner cost = FES cost to solve one system.

    A miner must solve one random square system per nonce. Expected
    number of solutions per system ~ 1 (Poisson, for a random square
    system over GF(2)). So cost ~ FES cost per nonce.
    """
    return fes_cost(n)


def cost_table(n_values: List[int]) -> List[AttackCostRow]:
    """Generate a cost table for a list of n values."""
    rows = []
    for n in n_values:
        rows.append(AttackCostRow(
            n=n,
            exhaustive_log2=exhaustive_cost(n),
            fes_log2=fes_cost(n),
            crossbred_log2=crossbred_cost(n),
            poly_method_log2=poly_method_cost(n),
            grover_log2=grover_cost(n),
            honest_fes_log2=honest_cost(n),
            notes=(
                "exhaustive naive upper bound; "
                "FES [BCC+10]; "
                "crossbred UNVERIFIED constant [JV17]; "
                "poly-method asymptotic [Din21] (impractical for n<200); "
                "Grover query model"
            ),
        ))
    return rows


def format_table(rows: List[AttackCostRow]) -> str:
    """Format the cost table as Markdown."""
    lines = [
        "| n | exhaustive (log2) | FES (log2) | crossbred (log2) | poly-method (log2) | Grover queries (log2) | honest FES (log2) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.n} "
            f"| {r.exhaustive_log2:.2f} "
            f"| {r.fes_log2:.2f} "
            f"| {r.crossbred_log2:.2f}* "
            f"| {r.poly_method_log2:.2f}** "
            f"| {r.grover_log2:.2f}*** "
            f"| {r.honest_fes_log2:.2f} |"
        )
    lines.append("")
    lines.append("* Crossbred constant is UNVERIFIED (see crossbred_cost docstring).")
    lines.append("** Asymptotic only; impractical for n < 200.")
    lines.append("*** Quantum query model; gate count higher.")
    lines.append("")
    lines.append("All costs in log2(bit ops) unless noted. See attack_cost.py for sources.")
    return "\n".join(lines)


if __name__ == "__main__":
    table = cost_table([16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64])
    print(format_table(table))
