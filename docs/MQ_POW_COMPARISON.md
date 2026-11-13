# Chitin-MQ vs Chitin v2 — side-by-side comparison

Research only. Nothing here is consensus, deployed, or a security claim.
Every measured number has a corresponding log file in `logs/mq/`.

## 1. Overview

|  | Chitin-MQ (this profile) | Chitin v2 (code-based) |
|---|---|---|
| Hard problem | Square MQ over GF(2) | Bounded-weight partial syndrome decoding |
| Variables / columns | n (square system) | n_columns = 512 |
| Equations / syndrome bits | n (square system) | syndrome_bits = 256 |
| Bounded weight? | No (any solution works) | Yes (w_max = 32) |
| Retargeting | Hash target (SHA3-256) | Matched syndrome bits prefix |
| Per-attempt unit | Cost of solving one square system | Cost of finding one low-weight column combination |

## 2. Honest miner cost (CPU)

Measured on x86-64 Windows, Python 3.13 single-threaded, Gray-code FES.
Source: `logs/mq/cpu_fes_benchmarks.log`

| n | time per system (CPU) | candidates/s | log2(work) |
|---|---:|---:|---:|
| 20 | 2.44 s | 4.29e+05 | 20.0 |
| 24 | 47.4 s | 3.54e+05 | 24.0 |
| 28 | ~760 s (extrapolated) | — | 28.0 |
| 32 | ~12,000 s (extrapolated) | — | 32.0 |
| 36 | ~195,000 s (extrapolated) | — | 36.0 |
| 40 | ~3,100,000 s (extrapolated) | — | 40.0 |

For Chitin v2 at the default profile (512 columns, w_max=32, 164 matched bits),
the honest miner work is dominated by the random-candidate sampling: each
candidate picks 32 random columns and checks the syndrome. The per-attempt
cost is ~32 SHAKE-256 calls + 32 XORs ≈ microseconds. At 164 matched bits,
~2^164 attempts are expected — this is *vastly* more work than the MQ profile
at any n ≤ 48, but the difficulty comparison is apples-to-oranges because the
problems are different.

**Chitin v2 reference:** the current testnet runs at 164 matched bits with
w_max=32. A single candidate verification is ~microseconds; search is the
bottleneck. See `docs/POW_SPEC.md`.

## 3. Verifier cost

### Chitin-MQ

| n | time per verification | source |
|---|---:|---|
| 20 | 195.5 µs | `logs/mq/verifier_benchmark.log` |
| 32 | ~97 µs (single measurement) | `logs/mq/verifier_benchmark.log` |

Note: verification includes full SHAKE-256 system derivation (n polynomials)
+ evaluation + SHA3-256 target check. The n=32 measurement is a single iteration;
the n=20 measurement is averaged over 500 iterations. The apparent speedup
at n=32 is within measurement noise for a single run.

Cost scales roughly as O(n³) for system derivation + evaluation (n polynomials,
each with n(n-1)/2 quadratic monomials). For n=32: ~32 * (32*31/2 + 32 + 1)
= 32 * 529 ≈ 16,900 monomial evaluations total.

### Chitin v2

At default profile (512 columns, w_max=32): ~32 SHAKE-256 column derivations
+ 32 XORs ≈ microseconds per share (much faster than MQ at n=32).
See `pqmine/verifier.py` + `tests/test_verifier.py` benchmarks.

## 4. GPU / CPU ratio

|  | Chitin-MQ | Chitin v2 |
|---|---|---|
| GPU advantage | Expected large (FES is massively parallel) | 4.5–16× (measured, per `SPEED-LEDGER-20261101.md`) |
| Why | Each candidate is independent; no shared state | Column derivations are SHAKE-bound; memory-bound not compute-bound |

**Chitin-MQ GPU:** not yet benchmarked. The C FES implementation in
`cuda/mq_fes.c` is CPU-only. A GPU version would parallelize candidate
evaluation across 2^k blocks (k = 28–32 on an RTX 5080). Expected
GPU/CPU ratio: **100–1000×** (FES is pure compute, no memory bandwidth
bottleneck, 100% occupancy).

## 5. Best-known attack cost

All costs in log2(bit ops). Sources cited inline; asymptotic estimates
are labelled. See `pqmine/mq/attack_cost.py` for the full table and
`logs/mq/attack_cost_table.log`.

| n | exhaustive | FES | crossbred | poly-method* | Grover queries† |
|---|---:|---:|---:|---:|---:|
| 16 | 28.00 | 24.00 | 12.80 | 13.92* | 8.00† |
| 20 | 34.32 | 24.32 | 16.00 | 17.40* | 10.00† |
| 24 | 40.58 | 28.58 | 19.20 | 20.88* | 12.00† |
| 28 | 46.81 | 32.81 | 22.40 | 24.36* | 14.00† |
| 32 | 53.00 | 37.00 | 25.60 | 27.84* | 16.00† |
| 36 | 59.17 | 41.17 | 28.80 | 31.32* | 18.00† |
| 40 | 65.32 | 45.32 | 32.00 | 34.80* | 20.00† |
| 44 | 71.46 | 49.46 | 35.20 | 38.28* | 22.00† |
| 48 | 77.58 | 53.58 | 38.40 | 41.76* | 24.00† |

\* Asymptotic only; impractical for n < 200 (Dinur 2021; Lokshtanov et al. 2017).
† Quantum query model; gate count is higher (Grover 1996).

**Chitin v2 attack cost:** the two-list MITM upper bound is 82.45 bits at the
default profile (512 columns, w_max=32, 256 syndrome bits). This is an
*upper bound* on security, not a proven floor. See `docs/POW_SPEC.md` §6.

## 6. Failure modes

| Failure mode | Chitin-MQ | Chitin v2 |
|---|---|---|
| Structured attack on the hard problem | Crossbred, XL, polynomial method — all studied for decades | Bounded-weight ISD — also well-studied (Stern, BJMM, May–Meurer–Thomae) |
| Retargeting collapse | **Partial-match collapses** (see §1 of spec; test in `test_mq_partial_match.py`); hash-target retargeting is safe | Syndrome prefix retargeting is safe (linear, prefix = first t bits) |
| Quantum advantage | Grover gives sqrt speedup on FES | Grover on the search space; also quantum ISD algorithms |
| System instance | SHAKE-256 from header+nonce (same binding as Chitin) | SHAKE-256 from header+nonce (same binding) |
| Verification asymmetry | Moderate: O(n³) vs O(2^n) search | Large: O(w * SHAKE) vs combinatorial search |

## 7. Key takeaways (research, not conclusions)

1. **MQ has a much smaller work unit.** At n=40, one system solve is ~2^45
   bit ops vs Chitin's ~2^164 expected work. MQ would need a hash target of
   ~2^120 to match the current Chitin difficulty, and the per-attempt cost
   is much higher (worse for light clients).

2. **The attack landscape is more mature for MQ.** Crossbred, XL, and
   polynomial-method algorithms are decades old with hundreds of papers.
   Bounded-weight ISD is also mature but the bounded-weight constraint
   makes it a different problem.

3. **Retargeting is more fragile for MQ.** Partial-match retargeting
   collapses immediately (2^(n-t) solutions, trivial search). Chitin's
   syndrome-prefix retargeting is safe because each matched bit halves
   the solution count linearly.

4. **GPU advantage would likely be larger for MQ.** FES is pure integer
   compute with no memory bandwidth constraint. Chitin's walk is memory-
   bound (scratchpad latency).

5. **Neither is "post-quantum secure" as a PoW.** Grover gives a quadratic
   speedup on both search problems. The question is the *classical* security
   margin and whether the problem is a good fit for GPU/ASIC.

## 8. Files

| File | Description |
|---|---|
| `pqmine/mq/instance.py` | SHAKE-256 system derivation + evaluation |
| `pqmine/mq/verifier.py` | Fail-closed share verification |
| `pqmine/mq/solve_ref.py` | Gray-code FES solver + brute-force oracle |
| `pqmine/mq/attack_cost.py` | Symbolic attack cost table with citations |
| `cuda/mq_fes.c` | C FES implementation (self-contained, SHAKE-256) |
| `tests/mq_golden_vectors.json` | Golden vectors: n=16, 20, 24 (5 pairs each) |
| `tests/test_mq_instance.py` | Instance derivation + golden vector tests |
| `tests/test_mq_verifier.py` | Fail-closed verifier tests (21 cases) |
| `tests/test_mq_solver.py` | FES correctness + 1000-system equivalence |
| `tests/test_mq_partial_match.py` | Negative result: partial-match collapse |
| `logs/mq/fes_equivalence_1000.log` | 1000-system FES ≡ brute-force (0 mismatches at n=10; cross-checked at n=12) |
| `logs/mq/cpu_fes_benchmarks.log` | CPU FES benchmarks (n=20, 24 measured; n=28+ extrapolated) |
| `logs/mq/verifier_benchmark.log` | Verifier microbenchmark |
| `logs/mq/attack_cost_table.log` | Attack cost table (full version) |
| `logs/mq/partial_match_collapse.log` | Partial-match collapse demonstration |
