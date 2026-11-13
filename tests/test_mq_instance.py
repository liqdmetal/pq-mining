"""Tests for Chitin-MQ instance derivation and evaluation."""

import json
import os
import pytest

from pqmine.mq.instance import derive_system, MQSystem, MQError, _eval_poly


GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "mq_golden_vectors.json")


def _load_golden():
    with open(GOLDEN_PATH) as f:
        return json.load(f)


class TestInstanceDerivation:
    def test_system_shape(self):
        sys = derive_system(b"test", 0, 8)
        assert sys.n == 8
        assert len(sys.polynomials) == 8

    def test_polynomial_bit_count(self):
        """Each polynomial has n*(n+1)/2 + 1 bits max."""
        for n in [8, 12, 16]:
            sys = derive_system(b"x", 0, n)
            expected_bits = n * (n + 1) // 2 + 1
            for p in sys.polynomials:
                assert p < (1 << expected_bits)

    def test_evaluate_zero_equals_constant(self):
        """At x=0, only constant term contributes."""
        sys = derive_system(b"abc", 42, 12)
        result = sys.evaluate(0)
        const_bits = 0
        for k, p in enumerate(sys.polynomials):
            if p & 1:
                const_bits |= (1 << k)
        assert result == const_bits

    def test_deterministic(self):
        """Same header+nonce+n → same system."""
        s1 = derive_system(b"test", 7, 10)
        s2 = derive_system(b"test", 7, 10)
        assert s1.polynomials == s2.polynomials

    def test_different_nonce_different_system(self):
        s1 = derive_system(b"test", 0, 10)
        s2 = derive_system(b"test", 1, 10)
        assert s1.polynomials != s2.polynomials

    def test_different_header_different_system(self):
        s1 = derive_system(b"a", 0, 10)
        s2 = derive_system(b"b", 0, 10)
        assert s1.polynomials != s2.polynomials

    def test_bad_header_rejected(self):
        with pytest.raises(MQError):
            derive_system(b"", 0, 8)
        with pytest.raises(MQError):
            derive_system("not bytes", 0, 8)  # type: ignore

    def test_bad_nonce_rejected(self):
        with pytest.raises(MQError):
            derive_system(b"x", -1, 8)
        with pytest.raises(MQError):
            derive_system(b"x", True, 8)  # type: ignore
        with pytest.raises(MQError):
            derive_system(b"x", 2**64, 8)

    def test_bad_n_rejected(self):
        with pytest.raises(MQError):
            derive_system(b"x", 0, 1)
        with pytest.raises(MQError):
            derive_system(b"x", 0, 0)
        with pytest.raises(MQError):
            derive_system(b"x", 0, True)  # type: ignore

    def test_bad_x_in_evaluate(self):
        sys = derive_system(b"x", 0, 8)
        with pytest.raises(MQError):
            sys.evaluate(-1)
        with pytest.raises(MQError):
            sys.evaluate(256)
        with pytest.raises(MQError):
            sys.evaluate(True)  # type: ignore


class TestGoldenVectors:
    def test_golden_file_exists(self):
        assert os.path.exists(GOLDEN_PATH), "mq_golden_vectors.json not found"

    def test_golden_n16_solutions(self):
        golden = _load_golden()
        for entry in golden:
            if entry["n"] != 16:
                continue
            sys = derive_system(
                entry["header"].encode(), entry["nonce"], entry["n"]
            )
            # Verify poly0 bitcount matches
            assert bin(sys.polynomials[0]).count("1") == entry["poly0_bitcount"]
            # Verify all solutions from golden file
            for sol in entry["all_solutions"]:
                assert sys.evaluate(sol) == 0, (
                    f"x={sol} should be a solution"
                )
            # Verify number of solutions
            count = sum(
                1 for x in range(1 << entry["n"]) if sys.evaluate(x) == 0
            )
            assert count == entry["num_solutions"]

    def test_golden_n20_fingerprint(self):
        """For n=20 we store poly0 bitcount and first few solutions."""
        golden = _load_golden()
        for entry in golden:
            if entry["n"] != 20:
                continue
            sys = derive_system(
                entry["header"].encode(), entry["nonce"], entry["n"]
            )
            assert bin(sys.polynomials[0]).count("1") == entry["poly0_bitcount"]
            for sol in entry["solutions"]:
                assert sys.evaluate(sol) == 0

    def test_golden_n24_fingerprint(self):
        golden = _load_golden()
        for entry in golden:
            if entry["n"] != 24:
                continue
            sys = derive_system(
                entry["header"].encode(), entry["nonce"], entry["n"]
            )
            assert bin(sys.polynomials[0]).count("1") == entry["poly0_bitcount"]
            for sol in entry["solutions"]:
                assert sys.evaluate(sol) == 0
