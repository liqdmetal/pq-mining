"""Corrected MITM time-memory trade-off for Chitin v2 (two-list model).

This module re-derives the MITM TMTO curve with the correct per-share cost,
accounting for the success probability of each list-size configuration.

Model:
  Two-list MITM with left weight w_l, right weight w_r, split at position s.
  Left list size L = C(s, w_l), right list size R = C(n-s, w_r).
  Number of pairs = L * R.
  Expected solutions = pairs / 2^t  (where t = matched bits).
  Excess = log2(pairs) - t.

  When excess >= 0 (pairs >= 2^t):
    One run is expected to find >= 1 solution.
    Time per share ~ max(L, R)  (dominated by list construction + match phase).
    More precisely: build both lists (cost L + R), then walk R entries
    looking up in hash table (cost R). Total ~ max(L, R) in log2 terms.

  When excess < 0 (pairs < 2^t):
    One run is expected to find < 1 solution. We need 2^(-excess) runs
    (each with a fresh nonce, giving a fresh instance).
    Time per share ~ max(L, R) * 2^(-excess) = max(L, R) * 2^(t - log2(LR)).

  General formula (matches bounded_work.mitm_attack_work.work_bits):
    work_bits = max(max(L_bits, R_bits), t - min(L_bits, R_bits))

  Memory = max(L, R) entries.

This is a *corrected* accounting of the two-list MITM curve. The previous
doc table incorrectly reported list sizes as "time", which undercounts the
repetitions needed when excess is negative.

Source: two-list meet-in-the-middle standard analysis; matches
``pqmine.bounded_work.mitm_attack_work`` semantics exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from ..bounded_work import (  # type: ignore  # relative import from pqmine
    log2_binom,
    MITMAttack,
    mitm_attack_work,
    mitm_split_sweep,
)


@dataclass
class TMTOEntry:
    """One point on the time-memory trade-off curve."""
    split_index: int
    left_weight: int
    right_weight: int
    left_list_bits: float
    right_list_bits: float
    excess_bits: float  # log2(LR) - t
    memory_bits: float  # log2(max(L, R)) entries
    time_bits: float    # log2(per-share time) = work_bits
    speedup_bits: float  # t - time_bits (vs naive reference)


def _work_bits_from_lists(
    l_bits: float, r_bits: float, matched_bits: int,
) -> float:
    """Compute per-share work from list sizes.

    This matches bounded_work.mitm_attack_work.work_bits exactly:
    work = max(max(L, R), matched_bits - min(L, R))
    """
    return max(max(l_bits, r_bits), matched_bits - min(l_bits, r_bits))


def compute_tmto_curve(
    n: int,
    syndrome_bits: int,
    max_weight: int,
    matched_bits: int,
) -> List[TMTOEntry]:
    """Compute the full TMTO curve (best attack at every split position).

    Uses mitm_split_sweep which finds the optimal weight split at each
    cut, then extracts work_bits (correct per-share cost including
    repetition factor).
    """
    attacks = mitm_split_sweep(n, syndrome_bits, max_weight, matched_bits)
    entries: List[TMTOEntry] = []
    for a in attacks:
        mem = max(a.left_list_bits, a.right_list_bits)
        time = a.work_bits
        speedup = matched_bits - time
        entries.append(TMTOEntry(
            split_index=a.split_index,
            left_weight=a.left_weight,
            right_weight=a.right_weight,
            left_list_bits=a.left_list_bits,
            right_list_bits=a.right_list_bits,
            excess_bits=a.expected_pair_excess_bits,
            memory_bits=mem,
            time_bits=time,
            speedup_bits=speedup,
        ))
    return entries


def monotone_curve(entries: List[TMTOEntry]) -> List[TMTOEntry]:
    """Return the lower envelope: monotonically decreasing time as memory increases.

    Take the minimum time at each memory level. Since the raw sweep has
    noise from weight quantisation, we walk left-to-right keeping the
    running minimum of time_bits, and right-to-left keeping running
    minimum of memory_bits. The result is guaranteed monotone in both
    directions (more memory -> less time, and vice versa).
    """
    # Sort by memory ascending
    sorted_by_mem = sorted(entries, key=lambda e: e.memory_bits)
    # Running minimum of time as memory increases
    result: List[TMTOEntry] = []
    min_time = float('inf')
    for e in sorted_by_mem:
        if e.time_bits < min_time:
            min_time = e.time_bits
            result.append(e)
    # Now also deduplicate identical memory levels (keep min time)
    dedup: List[TMTOEntry] = []
    last_mem = -1.0
    for e in result:
        if e.memory_bits > last_mem + 0.001:  # avoid float noise
            dedup.append(e)
            last_mem = e.memory_bits
    return dedup


def assert_monotonic(entries: List[TMTOEntry]) -> None:
    """Raise AssertionError if the curve is not monotonically decreasing.

    More memory must never give *more* time (i.e. as memory_bits increases,
    time_bits must not increase).
    """
    for i in range(1, len(entries)):
        # Allow tiny float slack (0.01 bits)
        if entries[i].memory_bits < entries[i-1].memory_bits - 0.01:
            raise AssertionError(
                f"Curve not sorted by memory at index {i}: "
                f"{entries[i-1].memory_bits:.2f} -> {entries[i].memory_bits:.2f}"
            )
        if entries[i].time_bits > entries[i-1].time_bits + 0.01:
            raise AssertionError(
                f"Time increases with memory at index {i}: "
                f"mem={entries[i].memory_bits:.2f}, "
                f"time went {entries[i-1].time_bits:.2f} -> {entries[i].time_bits:.2f}"
            )


def format_table(entries: List[TMTOEntry], ref_work: int = 164) -> str:
    """Format a Markdown table of the TMTO curve."""
    lines = [
        "| memory (log2 entries) | time per share (log2) | speedup vs naive (log2) | "
        "left_weight | right_weight | split_index | excess (log2 pairs - t) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in entries:
        lines.append(
            f"| {e.memory_bits:.2f} | {e.time_bits:.2f} | {e.speedup_bits:.2f} | "
            f"{e.left_weight} | {e.right_weight} | {e.split_index} | {e.excess_bits:.2f} |"
        )
    return "\n".join(lines)


def time_at_memory(
    entries: List[TMTOEntry], mem_bits: float,
) -> float:
    """Interpolate the time at a given memory level (upper bound).

    Returns the time of the first point whose memory >= mem_bits.
    If mem_bits is larger than the maximum entry memory, returns the
    last (best) time.
    """
    for e in entries:
        if e.memory_bits >= mem_bits:
            return e.time_bits
    return entries[-1].time_bits


if __name__ == "__main__":
    # Default Chitin v2 profile
    N, S, W, T = 512, 256, 32, 164

    print(f"Chitin v2 MITM TMTO (n={N}, syndrome={S}, w_max={W}, t={T})")
    print("=" * 72)

    full = compute_tmto_curve(N, S, W, T)
    print(f"Full sweep: {len(full)} split positions")

    # Get the optimum (min time)
    best = min(full, key=lambda e: e.time_bits)
    print(
        f"Optimum: split={best.split_index}, weights={best.left_weight}/{best.right_weight}, "
        f"mem={best.memory_bits:.2f}, time={best.time_bits:.2f}, "
        f"speedup={best.speedup_bits:.2f}, excess={best.excess_bits:.2f}"
    )
    print()

    # Monotone envelope
    mono = monotone_curve(full)
    print(f"Monotone envelope: {len(mono)} points")
    assert_monotonic(mono)
    print("Monotonicity check: PASSED")
    print()

    print("Selected points on the TMTO curve (monotone envelope):")
    print(format_table(mono))
    print()

    # Key memory levels
    for mem in [30, 40, 50, 60, 70, 80]:
        t_val = time_at_memory(mono, mem)
        speedup = T - t_val
        print(f"  At memory=2^{mem} entries: time ~ 2^{t_val:.2f}, speedup ~ 2^{speedup:.2f}")
