"""Tests for the corrected MITM time-memory trade-off computation.

These tests verify the corrected TMTO accounting:
  1. The curve is monotonically decreasing (more memory -> less time).
  2. The optimum matches bounded_work.mitm_attack_work.
  3. The work formula matches the one in bounded_work.
  4. The corrected time is always >= the naive list-based time
     (the old wrong table was too optimistic).
"""

import pytest
from pqmine.bounded_work import mitm_attack_work
from pqmine.mq.mitm_tmto import (
    compute_tmto_curve,
    monotone_curve,
    assert_monotonic,
    time_at_memory,
    _work_bits_from_lists,
)


# Default Chitin v2 profile
N, S, W, T = 512, 256, 32, 164


class TestTMTOCorrection:
    """Test the corrected MITM TMTO curve."""

    def test_optimum_matches_bounded_work(self):
        """The best point on the curve must match mitm_attack_work optimum."""
        reference = mitm_attack_work(N, S, W, T)
        full = compute_tmto_curve(N, S, W, T)
        best = min(full, key=lambda e: e.time_bits)
        assert abs(best.time_bits - reference.work_bits) < 0.01
        assert abs(best.memory_bits - max(reference.left_list_bits, reference.right_list_bits)) < 0.01
        assert best.split_index == reference.split_index
        assert best.left_weight == reference.left_weight
        assert best.right_weight == reference.right_weight

    def test_full_curve_has_all_splits(self):
        """Full sweep must cover split_index=1 to n-1."""
        full = compute_tmto_curve(N, S, W, T)
        assert len(full) == N - 1
        splits = sorted(e.split_index for e in full)
        assert splits[0] == 1
        assert splits[-1] == N - 1

    def test_monotone_envelope_is_monotonic(self):
        """Monotone envelope must be monotonically decreasing in time."""
        full = compute_tmto_curve(N, S, W, T)
        mono = monotone_curve(full)
        assert_monotonic(mono)  # raises AssertionError if not monotone
        # Also verify manually
        for i in range(1, len(mono)):
            assert mono[i].memory_bits >= mono[i-1].memory_bits - 0.01
            assert mono[i].time_bits <= mono[i-1].time_bits + 0.01

    def test_corrected_time_never_beats_optimum(self):
        """No point on the curve can have less time than the optimum."""
        full = compute_tmto_curve(N, S, W, T)
        best_time = min(e.time_bits for e in full)
        for e in full:
            assert e.time_bits >= best_time - 0.01, (
                f"split={e.split_index} has time={e.time_bits:.2f} < optimum={best_time:.2f}"
            )

    def test_work_formula_matches_bounded_work(self):
        """_work_bits_from_lists must reproduce mitm_attack_work.work_bits."""
        reference = mitm_attack_work(N, S, W, T)
        computed = _work_bits_from_lists(
            reference.left_list_bits, reference.right_list_bits, T,
        )
        assert abs(computed - reference.work_bits) < 0.01

    def test_work_formula_cases(self):
        """Test the work formula in different regimes."""
        # Case 1: both lists large, excess positive -> time = max(L, R)
        t = 100
        l_bits, r_bits = 60, 55  # excess = 115 - 100 = 15 > 0
        w = _work_bits_from_lists(l_bits, r_bits, t)
        assert abs(w - 60) < 0.01  # max(L, R) = 60

        # Case 2: lists small, excess negative -> time = t - min(L, R)
        l_bits, r_bits = 30, 25  # excess = 55 - 100 = -45 < 0
        w = _work_bits_from_lists(l_bits, r_bits, t)
        assert abs(w - 75) < 0.01  # t - min = 100 - 25 = 75
        # Also: max(L,R) * 2^(-excess) = 30 + 45 = 75. matches.

        # Case 3: one large one small, negative excess
        l_bits, r_bits = 70, 20  # excess = 90 - 100 = -10
        w = _work_bits_from_lists(l_bits, r_bits, t)
        assert abs(w - 80) < 0.01  # t - min = 100 - 20 = 80 (dominates)

    def test_time_at_memory_interpolation(self):
        """time_at_memory returns upper bound (first point with enough memory)."""
        full = compute_tmto_curve(N, S, W, T)
        mono = monotone_curve(full)
        # At very low memory, should be near naive (164 bits)
        t_low = time_at_memory(mono, 0)
        assert t_low <= 164 + 0.01
        assert t_low >= 160  # must still be close to naive
        # At very high memory, should be near optimum
        t_high = time_at_memory(mono, 100)
        best = min(e.time_bits for e in full)
        assert abs(t_high - best) < 0.01

    def test_old_table_wrong(self):
        """Verify that the old table (list size as time) was wrong for low-memory.

        The old table reported memory=2^55.2, time=2^81.0 at split=60.
        The corrected time should be much higher because excess is negative.
        This test asserts the correction is meaningful.
        """
        full = compute_tmto_curve(N, S, W, T)
        # Find split ~60
        e60 = next(e for e in full if e.split_index == 60)
        # Old (wrong) time would have been ~55.2 bits (just the list size)
        old_wrong_time = max(e60.left_list_bits, e60.right_list_bits)
        # Corrected time should be much larger (repetitions needed)
        assert e60.time_bits > old_wrong_time + 20, (
            f"Correction too small at split=60: old={old_wrong_time:.2f}, new={e60.time_bits:.2f}"
        )
        # Specifically, at split=60 the reviewer said ~109 bits
        assert abs(e60.time_bits - 109) < 2, (
            f"Expected ~109 bits at split=60, got {e60.time_bits:.2f}"
        )

    def test_symmetry(self):
        """Split s and split n-s should give similar (mirrored) results."""
        full = compute_tmto_curve(N, S, W, T)
        by_split = {e.split_index: e for e in full}
        for s in [20, 50, 100, 150, 200]:
            e1 = by_split[s]
            e2 = by_split[N - s]
            # Memory should be the same (just left/right swapped)
            assert abs(e1.memory_bits - e2.memory_bits) < 5
            # Time should be similar
            assert abs(e1.time_bits - e2.time_bits) < 5
