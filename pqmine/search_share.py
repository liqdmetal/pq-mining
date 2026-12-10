"""Small reference search that is actually compatible with the v2 verifier.

The CUDA/Numba decoupled benchmark intentionally uses a synthetic H and returns
only a syndrome/weight.  That is useful for hardware measurements, but it is
not a miner for the consensus verifier.  This module closes that boundary for
reference experiments only:

* derive H and s through ``verifier.py`` with the same header+nonce binding;
* retain the selected column support, not only its XOR;
* enforce distinctness and reject a walk whose support exceeds w_max;
* return a real ``Share`` and verify it before reporting success.

It is deliberately slow and CPU-only.  It is not a production miner, an ISD
solver, or evidence that the restricted walk is cryptographically sound.
"""

from __future__ import annotations

import time
import math
from dataclasses import dataclass
from typing import Callable

from .decoupled_trace import WalkInterrupted, trace_decoupled_walk
from .latency_bound import LatencyParameters, build_arena
from .verifier import (
    PoWParams,
    Share,
    Verdict,
    derive_instance,
    syndrome_mask,
    verify_share,
)


class SearchShareError(ValueError):
    """Invalid reference-search parameters."""

@dataclass(frozen=True)
class ReferenceSearchResult:
    """One bounded reference search over consecutive nonces."""

    share: Share | None
    verdict: Verdict | None
    nonces_tested: int
    steps_per_nonce: int
    selected_weight: int
    seconds: float
    stop_reason: str = "nonce_budget"
    # ``w_max`` versus the walk's observed weight tail (POW_SPEC §9 open item 2).
    #
    # MEASURED 2026-12-10 on the default profile (512 columns, 256 syndrome
    # bits, w_max=32, t=164) with steps=128 so the selector actually spreads:
    # 200 nonces gave mean 32.06, MIN 20, MAX 49 -- so 43.3% of walks exceeded
    # w_max and were refused. With steps == target_weight the selector pins
    # every walk at exactly the target and the tail is invisible (200/200 read
    # 32), which is why the spread has to be forced to measure it.
    #
    # The receipt used to publish only ``selected_weight``: the weight of the
    # LAST nonce tested. On the run above it read 28 while the true maximum was
    # 49. Worse, the two ways a search finds nothing produced an IDENTICAL
    # receipt -- "every walk refused by the cap" (structural: retrying cannot
    # reach a share, the parameters are wrong) and "every walk admissible, none
    # matched" (ordinary difficulty: more nonces would help). Those two want
    # opposite next actions, so the result now carries the tail and says which.
    max_weight_seen: int = 0
    walks_over_w_max: int = 0
    nonces_admissible: int = 0

    @property
    def found(self) -> bool:
        return self.share is not None and self.verdict is not None and self.verdict.valid

    @property
    def no_share_basis(self) -> str:
        """WHY no share came back. Four states, never collapsed into "not found".

        found                       a share was returned and self-verified
        no_nonce_was_tested         cancelled / deadline / nonce space ran out
                                    before a single walk completed. This is
                                    evidence of NOTHING; it is neither the cap
                                    nor difficulty.
        every_walk_over_w_max       at least one walk ran and NONE was admissible,
                                    so no amount of extra nonces reaches a
                                    share. Structural: fix target_weight or
                                    w_max, do not retry.
        admissible_but_no_match     at least one admissible walk, none matched.
                                    Ordinary difficulty: more nonces, or lower
                                    matched_bits.
        """
        if self.found:
            return "found"
        if self.nonces_tested == 0:
            return "no_nonce_was_tested"
        if self.nonces_admissible == 0:
            return "every_walk_over_w_max"
        return "admissible_but_no_match"

    def summary(self) -> dict:
        return {
            "found": self.found,
            "nonces_tested": self.nonces_tested,
            "steps_per_nonce": self.steps_per_nonce,
            "selected_weight": self.selected_weight,
            "max_weight_seen": self.max_weight_seen,
            "walks_over_w_max": self.walks_over_w_max,
            "nonces_admissible": self.nonces_admissible,
            "no_share_basis": self.no_share_basis,
            "seconds": round(self.seconds, 6),
            "stop_reason": self.stop_reason,
            "verdict": self.verdict.reason if self.verdict else "not found",
        }


def _search_nonce(
    header: bytes,
    nonce: int,
    pow_params: PoWParams,
    latency_params: LatencyParameters,
    target_weight: int,
    stop_reason: Callable[[], str | None] | None = None,
    max_rehashes_per_step: int = 4096,
) -> tuple[Share | None, int]:
    """Run one decoupled walk and return a verifier-compatible support."""
    if len(header) == 0:
        raise SearchShareError("header must be non-empty")
    if not (0 <= nonce < 2**64):
        raise SearchShareError("nonce must be a uint64")
    if not (0 < target_weight <= latency_params.steps):
        raise SearchShareError("target_weight must lie in (0, steps]")
    if target_weight > pow_params.n_columns:
        raise SearchShareError("target_weight cannot exceed available columns")

    columns, target = derive_instance(header, pow_params, nonce)
    if stop_reason is not None and (reason := stop_reason()) is not None:
        raise WalkInterrupted(reason)
    trace = trace_decoupled_walk(
        build_arena(header, latency_params), nonce, latency_params,
        columns, target_weight,
        stop_reason=stop_reason, max_rehashes_per_step=max_rehashes_per_step,
    )
    if stop_reason is not None and (reason := stop_reason()) is not None:
        raise WalkInterrupted(reason)
    if trace.weight > pow_params.w_max:
        return None, trace.weight

    mask = syndrome_mask(pow_params)
    if trace.selected_columns and (trace.syndrome & mask) == (target & mask):
        share = Share(header, nonce, tuple(sorted(trace.selected_columns)))
        verdict = verify_share(share, pow_params)
        if verdict.valid:
            return share, trace.weight
    return None, trace.weight


def search_reference(
    header: bytes,
    pow_params: PoWParams,
    latency_params: LatencyParameters,
    *,
    target_weight: int,
    first_nonce: int = 0,
    max_nonces: int = 256,
    deadline: float | None = None,
    cancelled: Callable[[], bool] | None = None,
    max_arena_bytes: int = 64 * 1024 * 1024,
    max_steps_per_nonce: int = 1_000_000,
    max_columns: int = 65536,
    max_rehashes_per_step: int = 4096,
) -> ReferenceSearchResult:
    """Search consecutive nonces and return a real, self-verified ``Share``.

    Use tiny ``matched_bits`` and a bounded nonce count in tests.  At chain
    difficulty the expected search is intentionally expensive; this function
    must not be called as a production miner. ``deadline`` is an absolute
    ``time.monotonic()`` value; cancellation is cooperative between phases
    and every 64 walk steps (also inside collision retries). One SHAKE/arena
    allocation cannot be interrupted; explicit arena/column limits bound it.
    Exhausted/interrupted results are inconclusive, never invalidity proofs.
    """
    if type(max_nonces) is not int or max_nonces <= 0:
        raise SearchShareError("max_nonces must be positive")
    if type(first_nonce) is not int or not (0 <= first_nonce < 2**64):
        raise SearchShareError("first_nonce must be a uint64")
    if type(header) is not bytes or not header:
        raise SearchShareError("header must be non-empty bytes")
    if type(target_weight) is not int or not 0 < target_weight <= min(
        latency_params.steps, pow_params.n_columns,
    ):
        raise SearchShareError("target_weight must fit steps and available columns")
    for value in (max_arena_bytes, max_steps_per_nonce, max_columns, max_rehashes_per_step):
        if type(value) is not int or value <= 0:
            raise SearchShareError("resource limits must be positive integers")
    if (latency_params.arena_bytes > max_arena_bytes
            or latency_params.steps > max_steps_per_nonce or pow_params.n_columns > max_columns):
        raise SearchShareError("search exceeds the configured resource envelope")
    if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
        raise SearchShareError("deadline must be a finite monotonic timestamp")
    if cancelled is not None and not callable(cancelled):
        raise SearchShareError("cancelled must be callable")

    def stop_reason() -> str | None:
        if cancelled is not None and cancelled():
            return "cancelled"
        if deadline is not None and time.monotonic() >= deadline:
            return "deadline"
        return None

    started = time.perf_counter()
    last_weight = 0
    nonces_tested = 0
    max_weight_seen = 0
    walks_over_w_max = 0
    nonces_admissible = 0
    stopped = "nonce_budget"
    for offset in range(max_nonces):
        reason = stop_reason()
        if reason is not None:
            stopped = reason
            break
        nonce = first_nonce + offset
        if nonce >= 2**64:
            stopped = "nonce_space"
            break
        try:
            share, last_weight = _search_nonce(
                header, nonce, pow_params, latency_params, target_weight,
                stop_reason, max_rehashes_per_step,
            )
        except WalkInterrupted as exc:
            stopped = str(exc)
            break
        nonces_tested += 1  # counts completed nonce attempts, not interrupted ones
        # The tail, accumulated over the whole run. `last_weight` alone is the
        # weight of the FINAL nonce -- measured 2026-12-10 it read 28 on a run
        # whose true maximum was 49 -- so it cannot answer POW_SPEC section 9's
        # w_max-versus-tail question and it cannot say why nothing was found.
        if last_weight > max_weight_seen:
            max_weight_seen = last_weight
        if last_weight > pow_params.w_max:
            walks_over_w_max += 1
        else:
            nonces_admissible += 1
        if share is not None:
            verdict = verify_share(share, pow_params)
            return ReferenceSearchResult(
                share=share,
                verdict=verdict,
                nonces_tested=nonces_tested,
                steps_per_nonce=latency_params.steps,
                selected_weight=last_weight,
                seconds=time.perf_counter() - started,
                stop_reason="found",
                max_weight_seen=max_weight_seen,
                walks_over_w_max=walks_over_w_max,
                nonces_admissible=nonces_admissible,
            )
    return ReferenceSearchResult(
        share=None,
        verdict=None,
        nonces_tested=nonces_tested,
        steps_per_nonce=latency_params.steps,
        selected_weight=last_weight,
        seconds=time.perf_counter() - started,
        stop_reason=stopped,
        max_weight_seen=max_weight_seen,
        walks_over_w_max=walks_over_w_max,
        nonces_admissible=nonces_admissible,
    )


__all__ = [
    "ReferenceSearchResult",
    "SearchShareError",
    "search_reference",
]
