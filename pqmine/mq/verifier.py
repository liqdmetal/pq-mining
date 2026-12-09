"""Fail-closed verifier for Chitin-MQ shares.

Acceptance rule (from MQ_POW_SPEC_DRAFT.md §2):

  1. header non-empty bytes; nonce uint64 (bool/float rejected);
     x an int in [0, 2^n).
  2. p_k(x) = 0 for every k = 1..n (instance re-derived from header+nonce).
  3. SHA3-256("CHITIN-MQ-T-V1" || prefix || x) < target.

The system and target are both re-derived from the share's header+nonce;
the miner supplies only x. Verification cost is n polynomial evaluations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .instance import MQError, MQSystem, _instance_prefix, derive_system


@dataclass(frozen=True)
class MQParams:
    """Consensus parameters for Chitin-MQ.

    n        -- number of variables = number of equations (square system)
    target   -- 256-bit hash target (difficulty, retargetable)
    """

    n: int = 32
    target: int = (1 << 200)  # research default, 256-bit space

    def __post_init__(self) -> None:
        if type(self.n) is not int or not (2 <= self.n <= 128):
            raise MQError("n must be int in [2, 128]")
        if type(self.target) is not int or isinstance(self.target, bool):
            raise MQError("target must be an integer")
        if not (0 < self.target < (1 << 256)):
            raise MQError("target must be in (0, 2^256)")


@dataclass(frozen=True)
class MQShare:
    """A candidate share: header, nonce, and candidate x in GF(2)^n."""

    header: bytes
    nonce: int
    x: int  # packed n-bit integer


@dataclass(frozen=True)
class MQVerdict:
    valid: bool
    reason: str
    equations_satisfied: int  # how many of the n equations are zero at x
    target_bits: int          # leading zero bits of the hash target check


def _hash_target(header: bytes, nonce: int, x: int, n: int) -> int:
    """Compute SHA3-256("CHITIN-MQ-T-V1" || prefix || x) as int."""
    prefix = _instance_prefix(header, nonce)
    x_bytes = x.to_bytes((n + 7) // 8, "big")
    digest = hashlib.sha3_256(b"CHITIN-MQ-T-V1" + prefix + x_bytes).digest()
    return int.from_bytes(digest, "big")


def _params_are_canonical(params: MQParams) -> bool:
    """Re-assert the parameter envelope at the consensus boundary.

    Same pattern as the Chitin verifier: ``frozen`` blocks normal
    assignment but not ``object.__setattr__``, so we re-check from
    raw values.
    """
    if type(params.n) is not int or not (2 <= params.n <= 128):
        return False
    if type(params.target) is not int or isinstance(params.target, bool):
        return False
    if not (0 < params.target < (1 << 256)):
        return False
    return True


def verify_share(share: MQShare, params: MQParams) -> MQVerdict:
    """Verify an MQ share against the fail-closed acceptance rule.

    Returns MQVerdict with valid=True only if all three conditions hold.
    Never raises: any malformed input returns valid=False with a reason.
    """
    # (0) Parameter envelope re-check (defense against object.__setattr__)
    if not _params_are_canonical(params):
        return MQVerdict(False, "malformed parameters", 0, 0)

    # (1) Type/range checks on the share fields
    header = getattr(share, "header", None)
    nonce = getattr(share, "nonce", None)
    x = getattr(share, "x", None)

    if not isinstance(header, bytes) or not header:
        return MQVerdict(False, "header must be non-empty bytes", 0, 0)

    if not isinstance(nonce, int) or isinstance(nonce, bool) or not (0 <= nonce < 2**64):
        return MQVerdict(False, "nonce must be a uint64", 0, 0)

    if not isinstance(x, int) or isinstance(x, bool) or not (0 <= x < (1 << params.n)):
        return MQVerdict(False, f"x must be in [0, 2^{params.n})", 0, 0)

    # (2) Derive the system from header+nonce and evaluate at x
    try:
        system: MQSystem = derive_system(header, nonce, params.n)
        result = system.evaluate(x)  # n-bit int: bit k = p_k(x)
    except (MQError, TypeError, ValueError, OverflowError, AttributeError):
        return MQVerdict(False, "instance derivation failed", 0, 0)

    equations_satisfied = params.n - bin(result).count("1")
    if result != 0:
        return MQVerdict(
            False,
            f"system not satisfied ({equations_satisfied}/{params.n} equations zero)",
            equations_satisfied,
            0,
        )

    # (3) Hash target check
    try:
        h = _hash_target(header, nonce, x, params.n)
    except (TypeError, ValueError, OverflowError):
        return MQVerdict(False, "hash target computation failed", params.n, 0)

    target_bits = 256 - h.bit_length() if h > 0 else 256
    if h >= params.target:
        return MQVerdict(
            False,
            f"hash target not met (h=2^{256 - target_bits if h > 0 else 256})",
            params.n,
            target_bits,
        )

    return MQVerdict(True, "valid", params.n, target_bits)


__all__ = [
    "MQParams",
    "MQShare",
    "MQVerdict",
    "verify_share",
]
