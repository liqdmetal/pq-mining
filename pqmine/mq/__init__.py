"""Chitin-MQ: multivariate-quadratic PoW comparison profile (research only).

This package implements a square-MQ PoW as a control experiment for
comparing against Chitin-PoW v2. Nothing here is consensus or deployed.

Modules:
    instance    -- derive a system of quadratic polynomials from header+nonce
    verifier    -- fail-closed share verification
    solve_ref   -- pure-Python brute force reference solver (n <= 20)
    attack_cost -- symbolic cost table for known MQ attack families
"""

from .instance import derive_system, MQSystem
from .verifier import (
    MQParams,
    MQShare,
    MQVerdict,
    verify_share,
)

__all__ = [
    "derive_system",
    "MQSystem",
    "MQParams",
    "MQShare",
    "MQVerdict",
    "verify_share",
]
