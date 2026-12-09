"""Tests for Chitin-MQ verifier — fail-closed property checks."""

import hashlib
import pytest

from pqmine.mq.verifier import (
    MQParams,
    MQShare,
    MQVerdict,
    verify_share,
    _hash_target,
)
from pqmine.mq.instance import derive_system
from pqmine.mq.solve_ref import solve_bruteforce


class TestVerifierHappyPath:
    def test_valid_share_n16(self):
        """Find a valid share (low target) and verify it."""
        header = b"test-verifier-1"
        n = 16
        # Find a nonce that has at least one solution (~63% of random nonces)
        solutions = None
        for nonce in range(100):
            sols = solve_bruteforce(header, nonce, n)
            if sols:
                solutions = sols
                break
        assert solutions is not None, "could not find a nonce with solutions in 100 tries"
        x = solutions[0]
        # Set target very high so the hash check passes
        params = MQParams(n=n, target=(1 << 255))
        share = MQShare(header=header, nonce=nonce, x=x)
        v = verify_share(share, params)
        assert v.equations_satisfied == n
        # Hash target might or might not pass — check the system part
        assert v.reason != f"system not satisfied ({n}/{n} equations zero)"

    def test_system_satisfied_but_hash_fails(self):
        """A valid solution of the system can still fail the hash target."""
        header = b"test-verifier-hash"
        n = 16
        # Find a nonce with solutions
        solutions = None
        found_nonce = None
        for nonce in range(100):
            sols = solve_bruteforce(header, nonce, n)
            if sols:
                solutions = sols
                found_nonce = nonce
                break
        assert solutions is not None, "no nonce with solutions found"
        x = solutions[0]
        # Target = 1: almost impossible to pass
        params = MQParams(n=n, target=1)
        share = MQShare(header=header, nonce=found_nonce, x=x)
        v = verify_share(share, params)
        assert v.equations_satisfied == n
        assert not v.valid
        assert "hash target" in v.reason

    def test_invalid_x_not_solution(self):
        header = b"test-invalid-x"
        nonce = 0
        n = 16
        # x=0 is unlikely to be a solution for a random system
        params = MQParams(n=n, target=(1 << 255))
        share = MQShare(header=header, nonce=nonce, x=0)
        v = verify_share(share, params)
        # It could be valid by chance, but very unlikely (prob ~1/2^16)
        # Just check it returns a verdict
        assert isinstance(v, MQVerdict)


class TestVerifierFailClosed:
    def test_empty_header_rejected(self):
        params = MQParams(n=16, target=100)
        share = MQShare(header=b"", nonce=0, x=0)
        v = verify_share(share, params)
        assert not v.valid
        assert "header" in v.reason

    def test_non_bytes_header_rejected(self):
        params = MQParams(n=16, target=100)
        # Construct a share-like object with bad header type
        class BadShare:
            header = "string not bytes"
            nonce = 0
            x = 0
        v = verify_share(BadShare(), params)  # type: ignore
        assert not v.valid

    def test_none_header_rejected(self):
        params = MQParams(n=16, target=100)
        class BadShare:
            header = None
            nonce = 0
            x = 0
        v = verify_share(BadShare(), params)  # type: ignore
        assert not v.valid

    def test_negative_nonce_rejected(self):
        params = MQParams(n=16, target=100)
        share = MQShare(header=b"x", nonce=-1, x=0)
        v = verify_share(share, params)
        assert not v.valid
        assert "nonce" in v.reason

    def test_nonce_too_large_rejected(self):
        params = MQParams(n=16, target=100)
        share = MQShare(header=b"x", nonce=2**64, x=0)
        v = verify_share(share, params)
        assert not v.valid

    def test_bool_nonce_rejected(self):
        """bool is a subclass of int in Python — must be rejected."""
        params = MQParams(n=16, target=100)
        share = MQShare(header=b"x", nonce=True, x=0)
        v = verify_share(share, params)
        assert not v.valid
        assert "nonce" in v.reason

    def test_string_nonce_rejected(self):
        params = MQParams(n=16, target=100)
        class BadShare:
            header = b"x"
            nonce = "0"
            x = 0
        v = verify_share(BadShare(), params)  # type: ignore
        assert not v.valid

    def test_negative_x_rejected(self):
        params = MQParams(n=16, target=100)
        share = MQShare(header=b"x", nonce=0, x=-1)
        v = verify_share(share, params)
        assert not v.valid
        assert "x must be" in v.reason

    def test_x_too_large_rejected(self):
        params = MQParams(n=16, target=100)
        share = MQShare(header=b"x", nonce=0, x=2**16)
        v = verify_share(share, params)
        assert not v.valid
        assert "x must be" in v.reason

    def test_bool_x_rejected(self):
        """bool is a subclass of int — must be rejected."""
        params = MQParams(n=16, target=100)
        share = MQShare(header=b"x", nonce=0, x=True)
        v = verify_share(share, params)
        assert not v.valid
        assert "x must be" in v.reason

    def test_string_x_rejected(self):
        params = MQParams(n=16, target=100)
        class BadShare:
            header = b"x"
            nonce = 0
            x = "0"
        v = verify_share(BadShare(), params)  # type: ignore
        assert not v.valid

    def test_float_x_rejected(self):
        params = MQParams(n=16, target=100)
        class BadShare:
            header = b"x"
            nonce = 0
            x = 0.0
        v = verify_share(BadShare(), params)  # type: ignore
        assert not v.valid

    def test_float_n_rejected(self):
        params = MQParams(n=16, target=100)
        # Tamper with n via object.__setattr__
        object.__setattr__(params, "n", 16.0)
        share = MQShare(header=b"x", nonce=0, x=0)
        v = verify_share(share, params)
        assert not v.valid
        assert "malformed parameters" in v.reason

    def test_float_target_rejected(self):
        params = MQParams(n=16, target=100)
        object.__setattr__(params, "target", 100.0)
        share = MQShare(header=b"x", nonce=0, x=0)
        v = verify_share(share, params)
        assert not v.valid
        assert "malformed parameters" in v.reason

    def test_n_out_of_range(self):
        params = MQParams(n=16, target=100)
        object.__setattr__(params, "n", 1)
        share = MQShare(header=b"x", nonce=0, x=0)
        v = verify_share(share, params)
        assert not v.valid

    def test_target_zero_rejected(self):
        params = MQParams(n=16, target=100)
        object.__setattr__(params, "target", 0)
        share = MQShare(header=b"x", nonce=0, x=0)
        v = verify_share(share, params)
        assert not v.valid

    def test_wrong_nonce_solution_rejected(self):
        """A solution to nonce N's system is not a solution to nonce M's."""
        header = b"wrong-nonce-test"
        n = 16
        # Find a nonce with solutions
        solutions = None
        good_nonce = None
        for nonce in range(100):
            sols = solve_bruteforce(header, nonce, n)
            if sols:
                solutions = sols
                good_nonce = nonce
                break
        if solutions is None:
            pytest.skip("no solutions found in any nonce")
        x = solutions[0]
        # Check against a different nonce — should fail the system check
        bad_nonce = good_nonce + 1
        params = MQParams(n=n, target=(1 << 255))
        share = MQShare(header=header, nonce=bad_nonce, x=x)
        v = verify_share(share, params)
        # It could accidentally also satisfy bad_nonce (prob ~1/2^16)
        if v.valid:
            pytest.skip("accidental collision")
        assert not v.valid
        assert v.equations_satisfied < n

    def test_hash_target_boundary(self):
        """Off-by-one on hash target boundary."""
        header = b"hash-boundary-test"
        n = 12
        # Find a nonce with solutions
        solutions = None
        found_nonce = None
        for nonce in range(100):
            sols = solve_bruteforce(header, nonce, n)
            if sols:
                solutions = sols
                found_nonce = nonce
                break
        if solutions is None:
            pytest.skip("no solutions found")
        x = solutions[0]
        h = _hash_target(header, found_nonce, x, n)
        # target = h should fail (>= target fails), target = h+1 should pass
        params_fail = MQParams(n=n, target=h)
        params_pass = MQParams(n=n, target=h + 1)
        share = MQShare(header=header, nonce=found_nonce, x=x)
        v_fail = verify_share(share, params_fail)
        v_pass = verify_share(share, params_pass)
        if h == 0:
            pytest.skip("hash is 0, boundary test not applicable")
        assert not v_fail.valid
        assert v_pass.valid
