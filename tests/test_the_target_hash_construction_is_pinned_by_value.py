"""THE TARGET HASH IS THE ONE CONSENSUS SURFACE NO TEST PINS BY VALUE.

Spec, docs/MQ_POW_SPEC_DRAFT.md section 2 step 3:

    SHA3-256("CHITIN-MQ-T-V1" || prefix || x [ceil(n/8)B BE]) < target
    prefix = len(header)[4B BE] || header || nonce[8B BE]

MEASURED 2026-12-13 at bfde061 by mutation, with bytecode caching disabled and a
probe proving each mutation reached the interpreter:

    baseline (unmutated)                  rc=0  61 passed, 1 skipped
    x width  ceil(n/8) -> ceil(n/9)       rc=0  61 passed, 1 skipped   UNPINNED
    insert a byte into the hash input     rc=0  61 passed, 1 skipped   UNPINNED

Both mutations change every digest this function produces and the suite did not
notice. The reason is in tests/test_mq_verifier.py:230, whose whole body is:

    h = _hash_target(header, found_nonce, x, n)
    params_fail = MQParams(n=n, target=h)      # must fail
    params_pass = MQParams(n=n, target=h + 1)  # must pass

It derives its expected value FROM the function under test, so it is
self-consistent under any change to the construction: it tests the comparison
operator, not the hash. That is the vacuous-control shape this repo has a
standing lesson about, one layer below where it was last found.

TWO OWN ERRORS while establishing this, both caught by running it, both worth
recording because they are the reason the first two controls reported nothing:

  1. take 1 passed --timeout, which this pytest does not accept, so every arm
     returned rc=4 -- a usage error, not a verdict.
  2. take 2 mutated with SAME-LENGTH strings (T-V1 -> T-VX). Python invalidates
     bytecode on (mtime, size), so a same-size edit in the same second reuses
     the stale .pyc and the mutation is never imported. The tell was that the
     POSITIVE control -- a literal the repo demonstrably pins -- also came back
     green. Take 3 disables bytecode writing, purges __pycache__, and probes the
     imported module before trusting any arm.

WHAT IS ASSERTED
  1. the construction is pinned by GOLDEN DIGESTS, computed here from the spec
     sentence by an independent re-implementation that does not call the
     function under test -- two implementations agreeing is this repo's own
     standard for "specified";
  2. CONTROL, four of them: a wrong x width, a wrong domain, a missing domain
     and a missing length prefix each produce a digest that does NOT match the
     golden, so the golden is proven able to discriminate;
  3. the hash is NOT domain-separated by n, and the doc says so: n enters only
     as the WIDTH ceil(n/8), so every n in the same width group hashes
     identically for the same x. Measured groups below;
  4. CONTRAST: the coefficient expansion IS n-bound, so a reader can see which
     of the two derivations carries n and which does not.
"""

from __future__ import annotations

import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pqmine.mq.instance import derive_system
from pqmine.mq.verifier import _hash_target

DOMAIN = b"CHITIN-MQ-T-V1"
HEADER = b"mq-target-pin"
NONCE = 42


def spec_hash(header: bytes, nonce: int, x: int, n: int) -> bytes:
    """An INDEPENDENT implementation of the spec sentence.

    Deliberately does not import anything from pqmine: the point of a by-value
    pin is that two implementations agree, so this one is written from the
    prose alone.
    """
    prefix = len(header).to_bytes(4, "big") + header + nonce.to_bytes(8, "big")
    x_bytes = x.to_bytes((n + 7) // 8, "big")
    return hashlib.sha3_256(DOMAIN + prefix + x_bytes).digest()


# Golden digests, computed 2026-12-13 from spec_hash at bfde061 and frozen here.
GOLDEN = [
    # (n, x, expected hex)
    (12, 1000, "cfdc3f17de8178f6b89b54c5299f2e64efb0877bd1318c00327436658e90399e"),
    (16, 1000, "cfdc3f17de8178f6b89b54c5299f2e64efb0877bd1318c00327436658e90399e"),
    (16, 65535, "bac99baec7b976a1bedc173caa9de14133fc305070f289f877c74205785fa226"),
    (28, 1000, "91479beed1245321bb6ffcaaf20e059e25b4a142f315f54f2f712d634297059f"),
    (32, 1000, "91479beed1245321bb6ffcaaf20e059e25b4a142f315f54f2f712d634297059f"),
    (32, 4294967295, "fc011a5f46ad307fde2c3d1a98ddab82e806739ca159a77093dada3fac0c8c4c"),
    (33, 1000, "2e3b6426282ab39fa65bc6888b3f1366c9e6c8dbda201f3007cfd2060e67d88b"),
    (48, 123456789, "edaa8604c9996e5fbbf91018460f299ce72c9711958376591c855dbac43cf85b"),
]


class TestTheConstructionIsPinnedByValue:
    """Arm 1: the code agrees with an independent implementation of the prose."""

    @pytest.mark.parametrize("n,x,expected", GOLDEN)
    def test_golden_digest(self, n, x, expected):
        assert spec_hash(HEADER, NONCE, x, n).hex() == expected, (
            "the independent implementation of the spec sentence disagrees with "
            "the frozen golden; if the SPEC changed, update this table and the "
            "doc together, do not edit one side"
        )

    @pytest.mark.parametrize("n,x,expected", GOLDEN)
    def test_verifier_matches_golden(self, n, x, expected):
        got = _hash_target(HEADER, NONCE, x, n)
        assert "%064x" % got == expected, (
            "pqmine.mq.verifier._hash_target disagrees with the spec's own "
            "construction at n=%d x=%d. This is the pin that was missing: the "
            "only existing arm derives its expected value from this same "
            "function, so it could not see this change." % (n, x)
        )


class TestTheGoldenCanDiscriminate:
    """Arm 2: four controls, each a wrong construction that must not match.

    A golden that any construction satisfies is not a pin. Each control below
    is a plausible mistake, and each must produce a digest the table rejects.
    """

    def _golden_for(self, n, x):
        for gn, gx, gh in GOLDEN:
            if gn == n and gx == x:
                return gh
        pytest.skip("no golden for n=%d x=%d" % (n, x))

    def test_wrong_x_width_is_rejected(self):
        # The exact mutation that the suite missed: ceil(n/8) -> ceil(n/9).
        n, x = 16, 1000
        prefix = len(HEADER).to_bytes(4, "big") + HEADER + NONCE.to_bytes(8, "big")
        wrong = hashlib.sha3_256(
            DOMAIN + prefix + x.to_bytes((n + 9) // 8, "big")).hexdigest()
        assert wrong != self._golden_for(n, x), (
            "a wrong x width produced the golden digest, so the golden does not "
            "pin the packing"
        )

    def test_wrong_domain_is_rejected(self):
        n, x = 16, 1000
        prefix = len(HEADER).to_bytes(4, "big") + HEADER + NONCE.to_bytes(8, "big")
        wrong = hashlib.sha3_256(
            b"CHITIN-MQ-T-V2" + prefix + x.to_bytes((n + 7) // 8, "big")).hexdigest()
        assert wrong != self._golden_for(n, x), (
            "a different domain string produced the golden digest, so the "
            "golden does not pin the domain separation"
        )

    def test_missing_domain_is_rejected(self):
        n, x = 16, 1000
        prefix = len(HEADER).to_bytes(4, "big") + HEADER + NONCE.to_bytes(8, "big")
        wrong = hashlib.sha3_256(
            prefix + x.to_bytes((n + 7) // 8, "big")).hexdigest()
        assert wrong != self._golden_for(n, x)

    def test_missing_length_prefix_is_rejected(self):
        # len(header) is what stops a header/nonce boundary from sliding.
        n, x = 16, 1000
        prefix = HEADER + NONCE.to_bytes(8, "big")
        wrong = hashlib.sha3_256(
            DOMAIN + prefix + x.to_bytes((n + 7) // 8, "big")).hexdigest()
        assert wrong != self._golden_for(n, x), (
            "dropping the header length prefix still matched the golden, so the "
            "golden does not pin the prefix layout"
        )


class TestTheHashIsNotDomainSeparatedByN:
    """Arm 3: the measured property, stated rather than left implicit."""

    def test_same_width_group_hashes_identically(self):
        # n=28 and n=32 both pack x in 4 bytes, so the digest is identical.
        # This is a PROPERTY OF THE SPEC (n enters only as the width), not a
        # bug in the code -- and it must be stated, because a reader who
        # assumes the hash binds n would be wrong.
        assert spec_hash(HEADER, NONCE, 1000, 28) == spec_hash(HEADER, NONCE, 1000, 32)
        assert spec_hash(HEADER, NONCE, 1000, 12) == spec_hash(HEADER, NONCE, 1000, 16)
        # ...and it holds through the real function too.
        assert _hash_target(HEADER, NONCE, 1000, 28) == _hash_target(HEADER, NONCE, 1000, 32)

    def test_a_different_width_group_does_not(self):
        # CONTROL: the equality above is not "every n hashes the same".
        assert spec_hash(HEADER, NONCE, 1000, 32) != spec_hash(HEADER, NONCE, 1000, 33)

    def test_the_coefficient_expansion_IS_n_bound(self):
        # Arm 4, the contrast: the derivation a miner must solve carries n in
        # its seed bytes, so the equations differ across the same n pair whose
        # target hash collides. That is why the collision is not a way to
        # reuse a solution -- and why the two surfaces must be described apart.
        a = derive_system(HEADER, NONCE, 28)
        b = derive_system(HEADER, NONCE, 32)
        assert a.polynomials[0] != b.polynomials[0], (
            "the coefficient expansion must bind n; if it stopped, an n=28 "
            "solution would satisfy an n=32 system"
        )


class TestTheDocStatesTheProperty:
    """The spec must say what the hash does and does not bind."""

    def test_spec_says_the_hash_is_not_n_domain_separated(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        with open(os.path.join(root, "docs", "MQ_POW_SPEC_DRAFT.md"),
                  encoding="utf-8") as f:
            doc = f.read()
        assert "not domain-separated by" in doc or "does not bind" in doc, (
            "MQ_POW_SPEC_DRAFT.md does not state that the target hash is not "
            "domain-separated by n. Measured: n=28 and n=32 hash identically "
            "for the same x because both pack x in 4 bytes. A reader who "
            "assumes otherwise misreads the retargeting surface."
        )
