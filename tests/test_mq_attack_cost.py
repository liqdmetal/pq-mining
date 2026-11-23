"""Tests for the MQ attack-cost table — specifically the crossbred constant.

The crossbred exponent (0.80) is UNVERIFIED in the literature sense: nobody in
this repo has matched it to Joux-Vitse's measured timings. That cannot be fixed
by picking a different number, and asserting on the number would just pin a
guess. What IS checkable, and is checked here:

  1. The break-even exponent `c* = 1 + log2(n)/n` is DERIVED from the FES cost
     already in the module, not asserted from a constant, and it is strictly
     decreasing in n with limit 1.
  2. `crossbred_speedup_log2` is strictly decreasing in c, so "the gap is a
     function of the unverified constant" is true in a checkable direction and
     a sensitivity sweep is meaningful.
  3. Every reported crossbred speedup is zero exactly at the break-even
     exponent — the sign boundary. Any table that reports a speedup with the
     exponent at or above break-even is a table claiming crossbred beats FES
     when it does not.

Each guard has a negative control: a case that MUST fail if the guard went
vacuous. The pattern is the one the lane already uses for gap pins.
"""

import math

import pytest

from pqmine.mq.attack_cost import (
    AttackCostRow,
    cost_table,
    crossbred_breakeven_constant,
    crossbred_cost,
    crossbred_speedup_log2,
    exhaustive_cost,
    fes_cost,
    format_table,
    grover_cost,
    honest_cost,
    poly_method_cost,
)

# The n values the module's own __main__ table and the doc table use.
N_VALUES = [16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64]


class TestCrossbredBreakeven:
    """The one part of the crossbred comparison that needs no unverified input."""

    def test_breakeven_is_derived_from_fes_cost(self):
        """c* must satisfy fes_cost(n) == c* * n exactly, for every n.

        This is the guard that keeps the break-even number honest: it is not a
        second magic constant, it is the existing FES cost re-arranged.
        """
        for n in N_VALUES:
            c_star = crossbred_breakeven_constant(n)
            assert c_star * n == pytest.approx(fes_cost(n), rel=0, abs=1e-12), n

    def test_breakeven_speedup_is_zero(self):
        """At c = c* the speedup must be exactly 0 — this is the sign boundary."""
        for n in N_VALUES:
            speedup = crossbred_speedup_log2(n, crossbred_breakeven_constant(n))
            assert abs(speedup) < 1e-9, (n, speedup)

    def test_breakeven_just_below_is_a_win_and_just_above_is_a_loss(self):
        """The boundary is real in BOTH directions, not one-sided.

        Control for the test above: if the speedup function were constant, the
        zero-at-breakeven assertion would still pass. Here a step below c* must
        be positive and a step above must be negative, so a function that
        ignores c cannot satisfy this.
        """
        for n in N_VALUES:
            c_star = crossbred_breakeven_constant(n)
            assert crossbred_speedup_log2(n, c_star - 0.01) > 0, n
            assert crossbred_speedup_log2(n, c_star + 0.01) < 0, n

    def test_breakeven_strictly_decreasing_and_tends_to_one(self):
        """c* is decreasing in n and approaches 1 from above."""
        values = [crossbred_breakeven_constant(n) for n in N_VALUES]
        for a, b in zip(values, values[1:]):
            assert a > b, values
        assert all(v > 1.0 for v in values)
        # n=2^20 gives 1 + 20/2^20 = 1.0000190; n=2^16 gives 1.0002441.
        # Assert the limit from the formula, not a guessed threshold.
        assert crossbred_breakeven_constant(1 << 20) < 1.00002
        assert crossbred_breakeven_constant(1 << 16) < 1.00025

    def test_breakeven_rejects_nonsense_n(self):
        """n < 1 has no cost; the function must refuse rather than return junk."""
        with pytest.raises(ValueError):
            crossbred_breakeven_constant(0)
        with pytest.raises(ValueError):
            crossbred_breakeven_constant(-8)

    def test_module_default_constant_is_below_breakeven_at_table_sizes(self):
        """The shipped 0.80 exponent must actually be a win on the doc's table.

        This is the claim the doc makes. If a future edit raised the constant
        above break-even at small n, the doc would be describing a non-attack
        and this test would catch it.
        """
        for n in N_VALUES:
            assert crossbred_cost(n) == pytest.approx(0.80 * n)
            assert crossbred_speedup_log2(n) > 0, n
            assert crossbred_breakeven_constant(n) > 0.80, n


class TestSpeedupSensitivity:
    """The gap depends on the unverified constant — prove it is a function of c."""

    def test_speedup_strictly_decreasing_in_c(self):
        n = 40
        prev = None
        for c in (0.50, 0.70, 0.80, 1.00, 1.13, 1.20):
            s = crossbred_speedup_log2(n, c)
            if prev is not None:
                assert s < prev, (c, s, prev)
            prev = s

    def test_speedup_matches_doc_example_at_n40(self):
        """docs section 3.1 states 13.32 log2 at n=40 with the 0.80 constant."""
        assert crossbred_speedup_log2(40) == pytest.approx(13.32, abs=0.005)

    def test_sensitivity_span_across_plausible_constants(self):
        """Report the honest range: even a pessimistic 0.95 is still a large gap.

        The point is that the CONCLUSION is robust even where the MAGNITUDE is
        not: no plausible exponent in [0.80, 0.95] turns this into a non-attack.
        """
        n = 40
        lo = crossbred_speedup_log2(n, 0.80)
        hi = crossbred_speedup_log2(n, 0.95)
        assert lo > hi > 0, (lo, hi)


class TestCostFunctions:
    """Guards on the rest of the table, so a refactor cannot silently move it."""

    def test_fes_equals_exhaustive_minus_naive_overhead(self):
        """FES and exhaustive share the 2^n term; FES saves the n^3 factor."""
        for n in N_VALUES:
            assert exhaustive_cost(n) - fes_cost(n) == pytest.approx(
                2 * math.log2(n), abs=1e-9
            )

    def test_costs_are_monotone_increasing(self):
        for fn in (exhaustive_cost, fes_cost, crossbred_cost, poly_method_cost,
                   grover_cost, honest_cost):
            values = [fn(n) for n in N_VALUES]
            for a, b in zip(values, values[1:]):
                assert b > a, (fn.__name__, values)

    def test_honest_cost_is_fes_cost(self):
        """A miner pays one FES solve per nonce; nothing else may drift in."""
        for n in N_VALUES:
            assert honest_cost(n) == fes_cost(n)

    def test_grover_is_half_n(self):
        for n in N_VALUES:
            assert grover_cost(n) == n / 2.0


class TestTable:
    """The rendered table must not contradict the computed values."""

    def test_table_row_count_matches_input(self):
        rows = cost_table(N_VALUES)
        assert len(rows) == len(N_VALUES)
        assert all(isinstance(r, AttackCostRow) for r in rows)

    def test_table_row_values_match_functions(self):
        for r in cost_table(N_VALUES):
            assert r.fes_log2 == fes_cost(r.n)
            assert r.crossbred_log2 == crossbred_cost(r.n)
            assert r.honest_fes_log2 == honest_cost(r.n)

    def test_rendered_table_still_labels_crossbred_unverified(self):
        """The asterisk is load-bearing — it must survive any formatting edit."""
        text = format_table(cost_table(N_VALUES))
        assert "UNVERIFIED" in text
        assert "* Crossbred constant is UNVERIFIED" in text
        # Every crossbred cell carries the marker.
        assert text.count("*\n") + text.count("* ") >= len(N_VALUES)

    def test_rendered_table_numbers_match_functions(self):
        text = format_table(cost_table([40]))
        row = [ln for ln in text.splitlines() if ln.startswith("| 40 ")][0]
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert float(cells[2]) == pytest.approx(fes_cost(40), abs=0.005)
        assert float(cells[3].rstrip("*")) == pytest.approx(crossbred_cost(40), abs=0.005)
