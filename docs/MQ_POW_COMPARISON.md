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

### Chitin-MQ — derivative-table Gray-code FES (C, WSL gcc 15.2 -O3 -march=native)

Source: `logs/mq/c_fes_benchmarks_r2.log`

| n | time per system (CPU, measured) | candidates/s (measured) | log2(solve work) |
|---|---:|---:|---:|
| 20 | 0.005 s | 2.2e+08 | 20.0 |
| 24 | 0.089 s | 1.9e+08 | 24.0 |
| 28 | 1.58 s | 1.7e+08 | 28.0 |
| 32 | 28.5 s | 1.5e+08 | 32.0 |
| 36 | 518 s | 1.3e+08 | 36.0 |
| 40 | — (running) | — | 40.0 |

*Benchmarks in progress; measured values fill in as they complete.*

**Note on work units:** Each row is the cost to solve *one* random square MQ system (expected ~1 solution). For a hash-target PoW with t target bits, the expected number of systems a miner must solve before finding one whose solution hash has t leading zeros is 2^t. So total honest work per block ≈ solve_cost(n) × 2^t.

### Chitin v2 — honest search cost

At the default profile (512 columns, 256 syndrome bits, w_max = 32):
- Expected honest work: 2^164 candidates per valid share
- Per-candidate cost: ~32 SHAKE-256 column derivations + 32 XORs (~microseconds)
- Source: `docs/POW_SPEC.md` §5, `pqmine/bounded_work.py` `expected_work_log2()`

## 3. Equal-honest-work comparison

To compare at equal expected honest work per block, we fix the total honest work
at 2^164 (Chitin v2's current honest cost at t = 164 matched bits) and compute
what MQ parameters would give the same honest work budget.

For MQ: honest_work = solve_cost(n) × 2^t, where t is the hash-target difficulty
and solve_cost(n) ≈ 2^n (FES enumerates all 2^n candidates, with roughly
constant work per candidate thanks to Gray-code incremental evaluation).

Setting honest_work = 2^164 = 2^n × 2^t → n + t = 164.

| Profile | n (variables) | t (target bits) | solve cost (log2) | total honest work (log2) | best-known attack (log2) | attack/honest margin |
|---|---:|---:|---:|---:|---:|---:|
| Chitin-MQ (option A) | 40 | 124 | 40.0 | 164.0 | 32.0 (crossbred*, unverified) | attack is **easier** than honest work |
| Chitin-MQ (option B) | 60 | 104 | 60.0 | 164.0 | 48.0 (crossbred*, unverified) | attack is **easier** than honest work |
| Chitin-MQ (option C) | 80 | 84 | 80.0 | 164.0 | 64.0 (crossbred*, unverified) | attack is **easier** than honest work |
| Chitin v2 (512/256/32) | — | 164 (matched bits) | — | 164.0 | 82.45 (two-list MITM) | attack is **easier** than honest work |

*Crossbred constant is UNVERIFIED (see §4). These are illustrative, not security claims.

**Interpretation:** Both profiles have the same qualitative structure — the best
known attack is significantly cheaper than honest search. The ratio is the
meaningful comparison, not the absolute cost. For Chitin v2, MITM attack cost
/ honest work ≈ 2^82.5 / 2^164 ≈ 2^(-81.5). For MQ with the unverified
crossbred estimate, the ratio would be even more favorable to the attacker
(crossbred exponent ~0.80n vs honest FES exponent ~n).

**Key caveat for MQ:** The crossbred constant has not been verified against
original-paper timings or MQEstimator. With a different (worse) constant, the
attack margin would change. This is why the crossbred column is marked
UNVERIFIED — do not use these numbers for security claims.

## 4. Best-known attack cost

All costs in log2(bit ops). Sources cited inline; asymptotic estimates
are labelled. See `pqmine/mq/attack_cost.py` for the full table and
`logs/mq/attack_cost_table.log`.

| n | exhaustive | FES | crossbred* | poly-method** | Grover queries*** |
|---|---:|---:|---:|---:|---:|
| 16 | 28.00 | 20.00 | 12.80 | 13.92 | 8.00 |
| 20 | 32.97 | 24.32 | 16.00 | 17.40 | 10.00 |
| 24 | 37.75 | 28.58 | 19.20 | 20.88 | 12.00 |
| 28 | 42.42 | 32.81 | 22.40 | 24.36 | 14.00 |
| 32 | 47.00 | 37.00 | 25.60 | 27.84 | 16.00 |
| 36 | 51.51 | 41.17 | 28.80 | 31.32 | 18.00 |
| 40 | 55.97 | 45.32 | 32.00 | 34.80 | 20.00 |
| 44 | 60.38 | 49.46 | 35.20 | 38.28 | 22.00 |
| 48 | 64.75 | 53.58 | 38.40 | 41.76 | 24.00 |

\* Crossbred constant is UNVERIFIED. Heuristic estimate (0.80·n); not matched
to original paper measurements. For a proper estimate, use MQEstimator
(Bellini, Makarim, Sanna, Verbel; mq-estimator.readthedocs.io).
Source: Joux-Vitse 2017 (crossbred algorithm); constant not verified.

\*\* Asymptotic only; impractical for n < 200 (Dinur 2021; Lokshtanov et al. 2017).

\*\*\* Quantum query model; gate count is higher (Grover 1996).

**Chitin v2 attack cost:** The two-list MITM upper bound is 82.45 bits at the
default profile (512 columns, w_max = 32, 164 matched bits). This is an
*upper bound* on the attacker's work, not a proven floor.
See `docs/POW_SPEC.md` §6, `pqmine/bounded_work.py` `mitm_attack_work()`.

## 5. Verifier cost

### Chitin-MQ

Averaged over 500-1000 iterations, Python 3.13 single-threaded.
Source: `logs/mq/verifier_benchmark.log`

| n | time per verification | iterations |
|---|---:|---:|
| 20 | 84.8 µs | 1000 |
| 32 | 214.5 µs | 1000 |
| 40 | 355.6 µs | 500 |

Verification includes: SHAKE-256 system derivation (n polynomials) +
evaluation at candidate x + SHA3-256 target check.
Cost scales roughly as O(n³) for system derivation + evaluation
(n polynomials, each with ~n²/2 quadratic monomials).

### Chitin v2

At default profile (512 columns, w_max = 32): ~32 SHAKE-256 column
derivations + 32 XORs per share. Sub-microsecond for the XOR check;
column derivation dominates.
See `docs/POW_SPEC.md` §4, `pqmine/verifier.py`.

## 6. GPU expectations (unmeasured)

The GPU / CPU ratio for MQ FES has **not been measured**. GPU FES is a
stretch goal per the spec; if implemented, it must respect the nvidia-smi
idle gate.

Qualitative expectations:
- FES is massively parallel (each candidate is independent, no shared state)
- Each candidate evaluation is pure compute (no memory bandwidth bottleneck)
- A GPU version would parallelize candidate evaluation across 2^k blocks
- Expected GPU/CPU ratio would likely be substantial, but the exact factor
  is unmeasured and should not be treated as a data point

**Chitin v2 GPU ratio:** Measured via the fraction test (1 CPU core vs 1 SM,
scaled linearly). Projection is 7.9-16.3× GPU advantage depending on walk
length. These are synthetic kernel projections, not whole-chip measurements.
See `docs/POW_SPEC.md` §6.

## 7. Failure modes

| Failure mode | Chitin-MQ | Chitin v2 |
|---|---|---|
| Structured attack on the hard problem | Crossbred, XL, polynomial method — all studied for decades | Bounded-weight ISD — also well-studied (Stern, BJMM, May–Meurer–Thomae) |
| Retargeting collapse | **Partial-match collapses** (see spec §1; test in `test_mq_partial_match.py`); hash-target retargeting is safe | Syndrome prefix retargeting is safe (linear, prefix = first t bits) |
| Quantum advantage | Grover gives sqrt speedup on FES search | Grover on the search space; also quantum ISD algorithms |
| System instance | SHAKE-256 from header+nonce (same binding as Chitin) | SHAKE-256 from header+nonce (same binding) |
| Verification asymmetry | Moderate: O(n³) vs O(2^n) search | Large: O(w * SHAKE) vs combinatorial search |

## 8. Key takeaways (research, not conclusions)

1. **MQ has a much smaller per-attempt work unit.** At n=40, one system
   solve is ~2^40 candidates vs Chitin's ~2^164 expected work. To match
   Chitin's total work, MQ would need a hash target of ~2^124, and the
   per-attempt cost is much higher (worse for light clients).

2. **Both have attack cost < honest cost.** The meaningful comparison is
   the *ratio* of best-known-attack cost to honest work. For Chitin v2
   at t=164, this ratio is ~2^(-81.5) (MITM / honest). For MQ at n=40
   with the UNVERIFIED crossbred estimate, the ratio would be even more
   attacker-favorable.

3. **Retargeting is more fragile for MQ.** Partial-match retargeting
   collapses immediately (2^(n-t) solutions, trivial search). Chitin's
   syndrome-prefix retargeting is safe because each matched bit halves
   the solution count linearly. MQ uses hash-target retargeting to avoid
   this, which trades away partial-match efficiency for safety.

4. **GPU advantage would likely be larger for MQ.** FES is pure integer
   compute with no memory bandwidth constraint. Chitin's walk is more
   memory-bound. But this is unmeasured for MQ — see §6.

5. **Neither is "post-quantum secure" as a PoW.** Grover gives a quadratic
   speedup on both search problems. The question is the *classical* security
   margin and whether the problem is a good fit for GPU/ASIC.

## 9. Files

| File | Description |
|---|---|
| `pqmine/mq/instance.py` | SHAKE-256 system derivation + evaluation |
| `pqmine/mq/verifier.py` | Fail-closed share verification |
| `pqmine/mq/solve_ref.py` | Gray-code FES solver + brute-force oracle |
| `pqmine/mq/attack_cost.py` | Symbolic attack cost table with citations |
| `cuda/mq_fes.c` | C FES implementation (derivative-table Gray-code + naive reference) |
| `tests/mq_golden_vectors.json` | Golden vectors: n=16, 20, 24 (5 pairs each) |
| `tests/test_mq_instance.py` | Instance derivation + golden vector tests |
| `tests/test_mq_verifier.py` | Fail-closed verifier tests (21 cases) |
| `tests/test_mq_solver.py` | FES correctness + 1000-system equivalence |
| `tests/test_mq_partial_match.py` | Negative result: partial-match collapse |
| `logs/mq/fes_equivalence_1000.log` | 1000-system FES = brute-force (0 mismatches at n=10; cross-checked at n=12) |
| `logs/mq/c_fes_benchmarks_r2.log` | C FES benchmarks (derivative Gray-code, measured) |
| `logs/mq/c_fes_equivalence_r2.log` | C FES equivalence (derivative vs naive, n=12..20) |
| `logs/mq/verifier_benchmark.log` | Verifier microbenchmark (averaged 500-1000 iterations) |
| `logs/mq/attack_cost_table.log` | Attack cost table (full version) |
| `logs/mq/partial_match_collapse.log` | Partial-match collapse demonstration |
