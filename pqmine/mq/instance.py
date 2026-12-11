"""Derive a square MQ system from header + nonce.

A system of n quadratic polynomials over GF(2) in n variables is expanded
from SHAKE-256 with the same instance-binding prefix as the Chitin
verifier (len(header) [4B BE] || header || nonce [8B BE]).

Each polynomial p_k is one bit vector of n*(n-1)/2 + n + 1 = n*(n+1)/2 + 1 bits,
expanded from the SHAKE-256 byte stream. Both the stream and the stored bitmask
index those bits the same way, ascending:

Bit order: little-endian within the SHAKE-256 byte stream, counted from bit 0;
The three coefficient groups occupy, in ascending bit order:

  bit 0            the constant term
  bits 1 .. n      the linear monomials x_0 .. x_{n-1}
  bits n+1 .. end  the quadratic monomials x_i*x_j with i < j, lexicographic order

The order is not arbitrary documentation: it is what derive_system, the evaluator in
this file and cuda/mq_fes.c all read, and tests/mq_golden_vectors.json pins the result.
See docs/MQ_POW_SPEC_DRAFT.md and the layout pin under tests/.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Tuple


class MQError(ValueError):
    """Malformed MQ input."""


def _instance_prefix(header: bytes, nonce: int) -> bytes:
    """Canonical instance binding for one header/nonce pair.

    Same format as the Chitin verifier: len(header) [4B BE] || header
    || nonce [8B BE]. Fail-closed on bad types.
    """
    if not isinstance(header, bytes) or not header:
        raise MQError("header must be non-empty bytes")
    if not isinstance(nonce, int) or isinstance(nonce, bool) or not (0 <= nonce < 2**64):
        raise MQError("nonce must be a uint64")
    return len(header).to_bytes(4, "big") + header + nonce.to_bytes(8, "big")


@dataclass(frozen=True)
class MQSystem:
    """A square MQ system over GF(2).

    polynomials[k] = bitmask of monomial coefficients for the k-th polynomial.
    The low-order bit is the constant term; then linear terms x_0..x_{n-1};
    then quadratic terms in lexicographic order (i<j).

    Storing each polynomial as a Python int (bitset) lets evaluation use
    bit operations and integer popcount.
    """

    n: int
    polynomials: Tuple[int, ...]  # length n

    def evaluate(self, x: int) -> int:
        """Evaluate the system at x (x is an n-bit integer).

        Returns an n-bit integer: bit k is p_k(x).
        """
        if not isinstance(x, int) or isinstance(x, bool):
            raise MQError("x must be an integer")
        if not (0 <= x < (1 << self.n)):
            raise MQError("x out of range")
        n = self.n
        result = 0
        for k, poly in enumerate(self.polynomials):
            val = _eval_poly(poly, x, n)
            if val:
                result |= (1 << k)
        return result


def _eval_poly(poly: int, x: int, n: int) -> int:
    """Evaluate a single polynomial (bitset) at x over GF(2).

    Popcount parity of (poly & mask) where mask is 1 for each monomial
    that is true at x.
    """
    # Constant term is bit 0
    mask = poly & 1
    rest = poly >> 1

    # Linear terms: bit 1..n correspond to x_0..x_{n-1}
    linear_mask = rest & ((1 << n) - 1)
    linear_active = linear_mask & x
    # Count parity of active linear bits
    if bin(linear_active).count("1") & 1:
        mask ^= 1

    # Quadratic terms: n*(n-1)/2 bits starting at bit n+1
    quad_bits = rest >> n
    # For each (i,j) with i<j, bit position = i*(2n - i - 1)/2 + (j - i - 1)
    # which is the lexicographic index. The monomial x_i*x_j is 1 iff both bits set.
    qidx = 0
    for i in range(n):
        if not (x >> i) & 1:
            qidx += (n - i - 1)
            continue
        for j in range(i + 1, n):
            if (x >> j) & 1:
                if (quad_bits >> qidx) & 1:
                    mask ^= 1
            qidx += 1
    return mask


def derive_system(header: bytes, nonce: int, n: int) -> MQSystem:
    """Derive a square MQ system (n variables, n equations) from header+nonce.

    Uses SHAKE-256 with domain separation "CHITIN-MQ-P-V1".
    Coefficient bits per polynomial: n*(n-1)/2 (quadratic) + n (linear) + 1 (constant).
    Bit order: little-endian within the digest byte stream.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise MQError("n must be an integer >= 2")
    if n > 128:
        raise MQError("n too large (research envelope)")

    prefix = _instance_prefix(header, nonce)
    bits_per_poly = n * (n - 1) // 2 + n + 1
    bytes_per_poly = (bits_per_poly + 7) // 8

    polys = []
    for k in range(n):
        seed = b"CHITIN-MQ-P-V1" + prefix + n.to_bytes(2, "big") + k.to_bytes(2, "big")
        digest = hashlib.shake_256(seed).digest(bytes_per_poly)
        # little-endian: first byte has low-order bits
        coeffs = int.from_bytes(digest, "little")
        # mask to exact bit count
        coeffs &= (1 << bits_per_poly) - 1
        polys.append(coeffs)

    return MQSystem(n=n, polynomials=tuple(polys))
