"""Verifier for Chitin-PoW v2 shares: the spec's acceptance rule, in code.

WHY A SEPARATE VERIFIER
-----------------------
The miner tracks distinctness with a used-set and reports a weight. A
verifier must trust NEITHER. Security of the PoW rests on what the
verifier independently recomputes from the share alone:

  1. The support is a SET of distinct column indices in range.  (F_2
     pigeonhole: a repeated column cancels, so a dishonest miner could
     pad weight for free. The verifier rejects duplicates outright.)
  2. |support| <= w_max.  Bounded weight, NOT exact: a heavier error is a
     WEAKER claim (larger solution set), so the verifier accepts anything
     at or under the cap and difficulty is set assuming the cap.
  3. XOR of the selected columns of H equals the target syndrome on the
     matched bits.  This is the SDP relation He^T = s (restricted to the
     difficulty's matched-bit prefix); it is the whole proof of work.
  4. H and s are derived from the header, not supplied by the miner.

Cost: |support| column SHAKE derivations, one target derivation, and
|support| XORs. Verification is
asymmetric with search by the nonce count (see spec), not the step count.

The walk (K steps, scratchpad, chain) is NOT re-executed. It is the search
procedure, not the proof. A share is valid iff (1)-(4) hold; how the miner
found it is irrelevant to acceptance. This is deliberate: it means the
walk can be changed, optimised or replaced without a consensus change, and
it means a GPU/CPU miner disagreement can never fork the chain -- only the
XOR check is consensus.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


class ShareError(ValueError):
    """Malformed share."""


@dataclass(frozen=True)
class PoWParams:
    """Consensus parameters. Fixed for the chain; see docs/POW_SPEC.md."""

    n_columns: int = 512
    syndrome_bits: int = 256       # n - k for rate 1/2
    w_max: int = 32                # bounded weight
    matched_bits: int = 164        # DIFFICULTY: retargetable, <= syndrome_bits

    def __post_init__(self) -> None:
        # Research parameter envelope, not a claimed security level. Larger
        # n does not establish a finite-instance post-quantum security floor.
        if any(type(value) is not int for value in (
            self.n_columns, self.syndrome_bits, self.w_max, self.matched_bits,
        )):
            raise ShareError("parameters must be integers")
        if not (1 < self.n_columns <= 2**32):
            raise ShareError("n_columns must fit the uint32 column-index domain")
        if not (0 < self.matched_bits <= self.syndrome_bits <= 64 * 64):
            raise ShareError("matched_bits must be in (0, syndrome_bits]")
        if not (0 < self.w_max < self.n_columns):
            raise ShareError("w_max must be in (0, n_columns)")


@dataclass(frozen=True)
class Share:
    header: bytes
    nonce: int
    support: tuple            # mathematical set: order does not affect validity


@dataclass(frozen=True)
class Verdict:
    valid: bool
    reason: str
    weight: int
    matched: int


def _instance_prefix(header: bytes, nonce: int) -> bytes:
    """Canonical instance binding for one header/nonce pair."""
    if not isinstance(header, bytes) or not header:
        raise ShareError("header must be non-empty bytes")
    # Strict fail-closed: bool is an int in Python, and a float/str nonce
    # would crash later on .to_bytes — the consensus boundary must reject,
    # never raise an unpredicted exception.
    if not isinstance(nonce, int) or isinstance(nonce, bool) or not (0 <= nonce < 2**64):
        raise ShareError("nonce must be a uint64")
    return (len(header).to_bytes(4, "big") + header
            + nonce.to_bytes(8, "big"))


def derive_columns(header: bytes, params: PoWParams, nonce: int = 0) -> tuple:
    """Parity-check columns from the bound header/nonce instance."""
    words = (params.syndrome_bits + 63) // 64
    prefix = _instance_prefix(header, nonce)
    return tuple(_derive_column(prefix, j, words) for j in range(params.n_columns))


def _derive_column(prefix: bytes, index: int, words: int) -> int:
    digest = hashlib.shake_256(
        b"CHITIN-POW-H-V2" + prefix + index.to_bytes(4, "big")
    ).digest(8 * words)
    return int.from_bytes(digest, "big")


def derive_selected_columns(
    header: bytes, params: PoWParams, support: tuple | list, nonce: int = 0,
) -> tuple[int, ...]:
    """Derive only the requested columns, in the supplied order.

    Bounded before allocation. This helper permits repeats for derivation;
    ``verify_share`` separately rejects duplicate indices in a witness.
    """
    if not isinstance(support, (tuple, list)) or len(support) > params.w_max:
        raise ShareError("selected columns exceed the bounded support envelope")
    if any(type(j) is not int or not 0 <= j < params.n_columns for j in support):
        raise ShareError("column index out of range or not an integer")
    prefix = _instance_prefix(header, nonce)
    words = (params.syndrome_bits + 63) // 64
    return tuple(_derive_column(prefix, j, words) for j in support)


def derive_target(header: bytes, params: PoWParams, nonce: int = 0) -> int:
    """Target syndrome from the bound header/nonce instance."""
    words = (params.syndrome_bits + 63) // 64
    prefix = _instance_prefix(header, nonce)
    return int.from_bytes(
        hashlib.shake_256(b"CHITIN-POW-S-V2" + prefix).digest(8 * words), "big"
    )


def derive_instance(header: bytes, params: PoWParams, nonce: int = 0) -> tuple[tuple[int, ...], int]:
    """Return the complete consensus instance ``(H, s)`` for one nonce.

    Keeping the two derivations behind one named helper prevents miners,
    audits, and tools from silently binding different fields or domains.
    """
    return derive_columns(header, params, nonce), derive_target(header, params, nonce)


def syndrome_mask(params: PoWParams) -> int:
    """Return the canonical top-``matched_bits`` syndrome mask."""
    total = 64 * ((params.syndrome_bits + 63) // 64)
    return ((1 << params.matched_bits) - 1) << (total - params.matched_bits)


# Private compatibility alias for existing internal callers.
_mask = syndrome_mask


def _params_are_canonical(params: PoWParams) -> bool:
    """Re-check the frozen parameter envelope at the consensus boundary.

    ``PoWParams.__post_init__`` validates, but ``frozen`` only blocks the
    normal attribute path: a caller can still install a float or an
    out-of-domain ``n_columns`` with ``object.__setattr__``. Verification must
    then fail closed with a verdict instead of hashing a float-derived
    instance, so the same envelope is re-asserted from the values themselves.
    """
    values = (
        params.n_columns, params.syndrome_bits, params.w_max,
        params.matched_bits,
    )
    if any(type(value) is not int for value in values):
        return False
    if not (1 < params.n_columns <= 2**32):
        return False
    if not (0 < params.matched_bits <= params.syndrome_bits <= 64 * 64):
        return False
    if not (0 < params.w_max < params.n_columns):
        return False
    return True


def verify_share(share: Share, params: PoWParams) -> Verdict:
    """Mathematical rules (1)-(4); support order is irrelevant.

    A network wire representation has additional canonical encoding rules.
    Use ``decode_pq_witness`` for the fixed 512/256/32 CHITINPQ codec.
    """
    # Reject oversized concrete containers before copying or hashing them. The
    # network payload has its own byte limit, but this function is also used as
    # a consensus boundary and must not allocate in proportion to an attacker-
    # supplied support far beyond w_max.
    # (0) Re-assert the parameter envelope before any support check consumes
    # it. ``frozen`` blocks assignment but not object.__setattr__, so a caller
    # can install a float, a bool or an out-of-domain n_columns. A consensus
    # boundary must answer with a verdict, never derive from such an instance.
    if not _params_are_canonical(params):
        return Verdict(False, "malformed parameters", 0, 0)

    raw_support = getattr(share, "support", None)
    if not isinstance(raw_support, (tuple, list)):
        return Verdict(False, "support is not an iterable sequence", 0, 0)
    try:
        if len(raw_support) > params.w_max:
            return Verdict(
                False,
                f"weight {len(raw_support)} > w_max {params.w_max}",
                len(raw_support),
                0,
            )
    except TypeError:
        return Verdict(False, "support is not an iterable sequence", 0, 0)

    try:
        support = tuple(raw_support)
    except (TypeError, ValueError):
        return Verdict(False, "support is not an iterable sequence", 0, 0)

    # (1) Support values must be plain integer column indices. Rejecting
    # malformed values here keeps the consensus verifier fail-closed instead
    # of leaking TypeError from comparisons or hashing. ``type(...) is int``,
    # not isinstance: an int subclass may override to_bytes and hash a column
    # other than the value that was range-checked, and the strict derivation
    # helper rejects subclasses anyway.
    if any(type(j) is not int for j in support):
        return Verdict(False, "column index is not an integer", len(support), 0)

    # (2) distinct, in range. Duplicates are the F_2 cancellation attack.
    if len(set(support)) != len(support):
        return Verdict(False, "duplicate column (F_2 cancellation attack)",
                       len(support), 0)
    if any(not (0 <= j < params.n_columns) for j in support):
        return Verdict(False, "column index out of range", len(support), 0)
    if not support:
        return Verdict(False, "empty support", 0, 0)

    # (3) bounded weight.
    if len(support) > params.w_max:
        return Verdict(False, f"weight {len(support)} > w_max {params.w_max}",
                       len(support), 0)

    # (4) Syndrome relation on the matched bits. H and s come from the
    # header/nonce instance, never from the submitted share.
    try:
        # Read header and nonce once so the target, every column and the mask
        # all bind to the same instance even for a share-like object with live
        # attributes that change between reads.
        header, nonce = share.header, share.nonce
        columns = derive_selected_columns(header, params, support, nonce)
        target = derive_target(header, params, nonce)
        mask = _mask(params)
    except (TypeError, ValueError, OverflowError, AttributeError):
        return Verdict(False, "malformed header or nonce", len(support), 0)

    acc = 0
    for column in columns:
        acc ^= column
    matched = (acc & mask) == (target & mask)
    matched_count = params.matched_bits if matched else 0
    if not matched:
        return Verdict(False, "syndrome mismatch on matched bits",
                       len(support), matched_count)
    return Verdict(True, "valid", len(support), matched_count)


PQ_WITNESS_MAGIC = b"CHITINPQ"
PQ_WITNESS_MAX_BYTES = 9 + 2 * 32


def encode_pq_witness(support: tuple | list) -> bytes:
    """Encode canonical fixed-profile support; reject rather than sort input.

    Format: CHITINPQ (8 bytes), weight (u8), ascending indices (u16 LE).
    Sorting is an explicit miner operation, never a parser normalization.
    """
    if not isinstance(support, (tuple, list)) or not 1 <= len(support) <= 32:
        raise ShareError("wire support weight must be in [1,32]")
    if any(type(j) is not int or not 0 <= j < 512 for j in support):
        raise ShareError("wire column index must be an integer in [0,512)")
    if any(a >= b for a, b in zip(support, support[1:])):
        raise ShareError("wire support must be strictly ascending")
    return PQ_WITNESS_MAGIC + bytes([len(support)]) + b"".join(
        j.to_bytes(2, "little") for j in support
    )


def decode_pq_witness(witness: bytes) -> tuple[int, ...]:
    """Reject malformed/noncanonical wire bytes before any instance hashing."""
    if type(witness) is not bytes or not 11 <= len(witness) <= PQ_WITNESS_MAX_BYTES:
        raise ShareError("invalid wire witness type or length")
    if witness[:8] != PQ_WITNESS_MAGIC:
        raise ShareError("invalid wire witness domain")
    count = witness[8]
    if not 1 <= count <= 32 or len(witness) != 9 + 2 * count:
        raise ShareError("invalid wire witness count or length")
    support = tuple(int.from_bytes(witness[i:i + 2], "little")
                    for i in range(9, len(witness), 2))
    if encode_pq_witness(support) != witness:
        raise ShareError("noncanonical wire witness")
    return support


def verify_pq_witness(header: bytes, nonce: int, witness: bytes, matched_bits: int) -> Verdict:
    """Fixed-profile wire validation followed by the mathematical verifier."""
    try:
        params = PoWParams(matched_bits=matched_bits)
        support = decode_pq_witness(witness)
    except (ShareError, TypeError, ValueError):
        return Verdict(False, "malformed wire witness or difficulty", 0, 0)
    return verify_share(Share(header, nonce, support), params)


def expected_work_log2(params: PoWParams) -> float:
    """Log2 of the honest random-candidate work, approximately ``t``.

    This is only the nonce/candidate sampling cost. It is not an attacker
    security estimate; the bounded-language attack analysis lives in
    ``pqmine.bounded_work`` and currently gives only an upper bound on
    security. No Stern/BJMM security claim is made here.
    """
    return float(params.matched_bits)


__all__ = [
    "PoWParams",
    "Share",
    "ShareError",
    "Verdict",
    "derive_columns",
    "derive_instance",
    "derive_selected_columns",
    "derive_target",
    "expected_work_log2",
    "syndrome_mask",
    "verify_share",
    "encode_pq_witness",
    "decode_pq_witness",
    "verify_pq_witness",
]
