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
| Reference miner per share | Solve one square MQ system (FES) | Random-candidate sampling at t matched bits |
| Per-attempt unit | Cost of solving one square system | Cost of finding one low-weight column combination |

## 2. Honest miner cost (CPU)

### Chitin-MQ — derivative-table Gray-code FES (C, WSL gcc 15.2 -O3 -march=native)

Source: `logs/mq/c_fes_benchmarks_r3.log`

| n | time per system (CPU, measured) | candidates/s (measured) | log2(solve work) |
|---|---:|---:|---:|
| 20 | 0.005 s | 2.2e+08 | 20.0 |
| 24 | 0.089 s | 1.9e+08 | 24.0 |
| 28 | 1.58 s | 1.7e+08 | 28.0 |
| 32 | 28.5 s | 1.5e+08 | 32.0 |
| 36 | 518 s | 1.3e+08 | 36.0 |
| 40 | 8891 s | 1.2e+08 | 40.0 |
| 44 | — (not measured; would take ~37 h) | — | 44.0 |

**Per-share cost note:** Each row is the cost to solve *one* random square MQ system
(expected ~1 solution). For a hash-target PoW with t target bits, the expected number
of systems a miner must solve before finding one whose solution hash has t leading
zeros is 2^t. So total honest work per block = solve_cost(n) x 2^t.

The factor is measured, not assumed, and it is NOT exactly 2^t: a run returns **0.9450**
solutions on average (400 nonces at n=12), so a run yields that many candidates and the runs
per accepted share is **1/0.9450 = 1.0582**. At 4-sigma this sample cannot separate that
from 1 -- the sample variance of the printed histogram is 0.914, so the standard error of the
mean is 0.048 and the factor is 1.058 +/- 0.054 -- which
is why the table states `2^t` and this note states the 5.8% bound instead of folding an
unmeasured constant into a column. `1/(1-p0)`, the constant the spec used to state, is wrong
here for the same reason: it assumes at most one solution per run while 23.5% of nonces
return two or more, and the miner tests every one.

**Equivalence verified:** derivative-table FES matches naive evaluation on 1150
systems across n=12..20 (0 mismatches). See `logs/mq/c_fes_equivalence_r2.log`.

### Chitin v2 — reference search cost

At the default profile (512 columns, 256 syndrome bits, w_max = 32):
- Expected per-share work: 2^164 candidates (naive random sampling at t = 164 matched bits)
- Per-candidate cost: ~32 SHAKE-256 column derivations + 32 XORs (~microseconds)
- Source: `docs/POW_SPEC.md` §5, `pqmine/bounded_work.py` `expected_work_log2()`

The reference miner is naive random-candidate sampling, which is what the
matched-bits difficulty knob is calibrated to.

## 3. Per-share algorithm comparison (reference miner vs best known)

The meaningful comparison is the **per-share speedup of the best-known algorithm
over the reference miner**, along with the memory it needs. The hash-target or
matched-bits difficulty factor cancels out (it applies identically to every
algorithm), so the speedup ratio is the figure of merit.

### 3.1 Chitin-MQ (reference = FES)

| algorithm | time per share (log2) | memory (log2) | speedup vs FES (log2) | status / source |
|---|---:|---:|---:|---|
| FES (reference) | ~n + log2(n) | ~n^2/64 (system storage) | 0.0 | measured (derivative Gray-code, this work) |
| crossbred | 0.80 n | small (linear algebra workspace) | ~0.20 n | **UNVERIFIED** constant [JV17]; see §4 |
| poly-method | 0.87 n | polynomial in n | ~0.13 n | asymptotic only, impractical for n<200 [Din21] |
| Grover (quantum queries) | n/2 | quantum oracle | ~n/2 | query model, not gate count [Grover 1996] |

Example at n=40:

| algorithm | time per share (log2) | memory (log2 bytes) | speedup vs FES (log2) | status |
|---|---:|---:|---:|---|
| FES (reference) | 45.32 | ~13.7 (13 KB) | 0.00 | measured |
| crossbred | 32.00* | small (LA workspace) | 13.32* | UNVERIFIED constant |
| poly-method | 34.80** | polynomial | 10.52** | asymptotic, impractical |
| Grover queries | 20.00*** | quantum oracle | 25.32*** | query model |

*crossbred constant UNVERIFIED — 0.80n is a heuristic. For a proper estimate,
use MQEstimator (Bellini, Makarim, Sanna, Verbel).*

**Caveat for the MQ profile:** If crossbred (or any other algebraic algorithm)
is actually faster than FES in practice, then the *real* reference miner is
crossbred, not FES, and the security margin should be measured against that.
With the UNVERIFIED 0.80n constant, crossbred would be ~2^13 faster at n=40,
which is large enough to shift the entire margin analysis. This is why the
crossbred column is marked UNVERIFIED — do not treat these numbers as a security
claim.

**What is verifiable here (added 2026-11-23).** The exponent is not verifiable, but the *boundary* is. Crossbred (modelled `c·n`) beats FES (`n + log2 n`) exactly when `c < 1 + log2(n)/n`. That break-even exponent is derived from the FES cost already in this repo, needs no external constant, is strictly decreasing in n, and tends to 1:

| n | 16 | 24 | 32 | 40 | 48 | 64 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| break-even `c*` | 1.250 | 1.191 | 1.156 | 1.133 | 1.116 | 1.094 | 1.0098 |

So the honest statement about the uncertainty is narrower than "we don't know the constant": any exponent at or above `c*` makes crossbred *strictly worse than FES*, i.e. not an attack at all. The uncertainty only reopens the question for `c < c*`, where the gap is a monotone function of c (`crossbred_speedup_log2(n, c)`). Both facts are pinned by `tests/test_mq_attack_cost.py` with negative controls, including a sensitivity sweep — so a future edit that quietly raises the constant past break-even moves a test rather than the prose.

### 3.2 Chitin v2 (reference = naive random sampling at t=164)

| algorithm | time per share (log2) | memory (log2) | speedup vs reference (log2) | source |
|---|---:|---:|---:|---|
| Naive random sampling (reference) | 164.00 | negligible | 0.00 | `docs/POW_SPEC.md` §5 |
| Walk search (practical miner) | ~164 | ~8 MB (scratchpad) | ~0 | `docs/POW_SPEC.md` §2/§7 |
| Two-list MITM (best memory=time point) | 82.45 | 82.45 | 81.55 | `pqmine/bounded_work.py` `mitm_attack_work()` |

**The central finding for Chitin v2:** The matched-bits difficulty knob is
calibrated to naive sampling (2^164 per share), but a two-list meet-in-the-middle
finds a valid share in ~2^82.5 time with ~2^82.5 memory. That is a ~2^81.5 speedup.

Whether this matters in practice depends entirely on memory. 2^82 entries is
physically infeasible today (each entry is a syndrome + column index, so
~2^82 x 64 bytes ≈ 3 x 10^26 bytes ≈ 300 yottabytes).

### 3.3 Chitin v2 — time–memory trade-off (corrected)

The MITM can be run with less memory by using smaller lists (splitting at a
different column index). However, when lists are small the expected number
of matching pairs is far below 1 per run (negative pair excess), so the
attacker must repeat the attack with fresh nonces until they get lucky.

**Correct per-share cost formula** (matches `bounded_work.mitm_attack_work`):

    work_bits = max( max(|L|, |R|),  t - min(|L|, |R|) )

Where:
- `max(|L|, |R|)` is the cost to build and search the larger list
- `t - min(|L|, |R|)` is the number of repetitions needed when excess is negative
  (excess = log2(|L|*|R|) - t)

The table below shows the monotone lower-envelope of the trade-off curve
computed by `pqmine/mq/mitm_tmto.py` for the default profile
(512 columns, 256 syndrome bits, w_max = 32, t = 164 matched bits).
It is guaranteed monotonic: more memory never costs more time.

| memory (log2 entries) | time per share (log2) | speedup vs naive (log2) | left_weight | right_weight | split_index | excess (log2 pairs - t) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 164.00 | 0.00 | 0 | 1 | 511 | -164.00 |
| 8.97 | 155.15 | 8.85 | 5 | 1 | 11 | -146.18 |
| 16.89 | 147.50 | 16.50 | 9 | 2 | 19 | -130.62 |
| 24.18 | 140.69 | 23.31 | 13 | 3 | 26 | -116.51 |
| 31.01 | 133.88 | 30.12 | 16 | 4 | 33 | -102.87 |
| 37.48 | 127.00 | 37.00 | 20 | 5 | 40 | -89.52 |
| 43.65 | 121.10 | 42.90 | 23 | 6 | 46 | -77.45 |
| 49.55 | 115.24 | 48.76 | 25 | 7 | 52 | -65.68 |
| 55.17 | 109.00 | 55.00 | 24 | 8 | 60 | -53.83 |
| 60.53 | 103.94 | 60.06 | 23 | 9 | 69 | -43.41 |
| 65.54 | 98.54 | 65.46 | 22 | 10 | 82 | -33.00 |
| 70.18 | 93.89 | 70.11 | 21 | 11 | 98 | -23.71 |
| 74.38 | 89.66 | 74.34 | 20 | 12 | 119 | -15.28 |
| 77.91 | 86.12 | 77.88 | 19 | 13 | 145 | -8.21 |
| 80.69 | 83.38 | 80.62 | 18 | 14 | 177 | -2.69 |
| 82.45 | 82.45 | 81.55 | 17 | 15 | 215 | +0.89 |

**Headline numbers:**
- Difficulty is calibrated to naive sampling (2^164 per share).
- Best-known two-list MITM: 2^82.45 time at 2^82.45 memory (81.55-bit speedup).
- At realistic memory levels the speedup is much smaller:
  - 2^30 memory (~1 billion entries, ~64 GB): time ~ 2^134, speedup ~ 2^30
  - 2^40 memory (~1 trillion entries, ~64 TB): time ~ 2^121, speedup ~ 2^43
  - 2^50 memory (~1 quadrillion entries, ~64 PB): time ~ 2^109, speedup ~ 2^55

**Correction note (r3):** The previous table incorrectly reported list size as
time, which omitted the repetition factor needed when pair excess is negative.
That gave rows with time *below* the optimum (e.g. 2^79.9 at split=70), which
was impossible — you cannot beat the optimal memory=time point. The corrected
curve is strictly monotonic and the optimum is indeed at 2^82.45.

Source: `pqmine/mq/mitm_tmto.py`, `logs/mq/mitm_tmto_corrected.log`,
`tests/test_mq_mitm_tmto.py` (9 tests including monotonicity assertion).

**Important caveat:** These are upper bounds, not proven hardness. The MITM
analysis shows that *at least one* algorithm achieves this speedup; better
algorithms may exist (e.g. BJMM, May–Meurer–Thomae, ISD variants). The
corrected curve above uses the two-list model only.

## 4. Best-known attack cost table (MQ)

All costs in log2(bit ops). See `pqmine/mq/attack_cost.py` for the full table
and `logs/mq/attack_cost_table.log`.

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
| Verification asymmetry | Moderate: O(n³) vs O(2^n) search | Large: O(w x SHAKE) vs combinatorial search |

## 8. Key takeaways (research, not conclusions)

1. **Both profiles have a gap between the reference miner and the best-known
   algorithm.** The gap is what matters, not the absolute cost.

2. **Chitin-MQ's gap: poorly quantified.** The crossbred constant is UNVERIFIED.
   With the heuristic 0.80n estimate, the gap would be ~2^(0.2n) — e.g. ~2^8
   at n=40. But if crossbred is actually slower, or if algebraic attacks on
   random square systems are not competitive with FES in practice, the gap
   could be much smaller. The polynomial method is even more uncertain
   (asymptotic only, not competitive for n < 200).

3. **Chitin v2's gap: better understood but huge at high memory.** The two-list
   MITM is a simple, constructive upper bound with no hidden constants: at
   memory = time ≈ 2^82.5, it is ~2^81.5 faster than the naive reference
   miner. However, this requires ~2^82 entries of memory, which is physically
   infeasible. At memory levels accessible today, the speedup is smaller but
   still very large (e.g. ~2^50 at 2^40 entries — which is still ~640 TB).

4. **The qualitative structure is similar.** Both profiles have a naive
   reference miner, a substantially faster algorithm, and the gap depends
   on memory. The difference is that MQ's faster algorithm (crossbred) is
   unverified and its constant is uncertain, while Chitin's faster algorithm
   (MITM) is simple and its cost is exact, but requires enormous memory to
   achieve the theoretical maximum speedup.

5. **Retargeting is more fragile for MQ.** Partial-match retargeting
   collapses immediately (2^(n-t) solutions, trivial search). Chitin's
   syndrome-prefix retargeting is safe because each matched bit halves
   the solution count linearly. MQ uses hash-target retargeting to avoid
   this, which trades away partial-match efficiency for safety.

6. **Neither is "post-quantum secure" as a PoW.** Grover gives a quadratic
   speedup on both search problems. The question is the *classical* security
   margin and whether the problem is a good fit for GPU/ASIC.

## 9. Files

| File | Description |
|---|---|
| `pqmine/mq/instance.py` | SHAKE-256 system derivation + evaluation |
| `pqmine/mq/verifier.py` | Fail-closed share verification |
| `pqmine/mq/solve_ref.py` | Gray-code FES solver + brute-force oracle |
| `pqmine/mq/attack_cost.py` | Symbolic attack cost table with citations |
| `pqmine/mq/mitm_tmto.py` | Chitin v2 MITM time–memory trade-off (corrected, monotone envelope) |
| `cuda/mq_fes.c` | C FES implementation (derivative-table Gray-code + naive reference) |
| `tests/mq_golden_vectors.json` | Golden vectors: n=16, 20, 24 (5 pairs each) |
| `tests/test_mq_instance.py` | Instance derivation + golden vector tests |
| `tests/test_mq_verifier.py` | Fail-closed verifier tests (21 cases) |
| `tests/test_mq_solver.py` | FES correctness + 1000-system equivalence |
| `tests/test_mq_partial_match.py` | Negative result: partial-match collapse |
| `tests/test_mq_mitm_tmto.py` | MITM TMTO monotonicity + correctness tests (9 tests) |
| `logs/mq/fes_equivalence_1000.log` | 1000-system FES = brute-force (0 mismatches at n=10; cross-checked at n=12) |
| `logs/mq/c_fes_benchmarks_r2.log` | C FES benchmarks (derivative Gray-code, measured) |
| `logs/mq/c_fes_benchmarks_r3.log` | C FES benchmarks r3 — adds n=40 measurement (8891 s, 1.24e8 cand/s) |
| `logs/mq/c_fes_equivalence_r2.log` | C FES equivalence (derivative vs naive, n=12..20, 1150 systems) |
| `logs/mq/verifier_benchmark.log` | Verifier microbenchmark (averaged 500-1000 iterations) |
| `logs/mq/attack_cost_table.log` | Attack cost table (full version) |
| `logs/mq/partial_match_collapse.log` | Partial-match collapse demonstration |
| `logs/mq/mitm_tmto_corrected.log` | Chitin v2 MITM time–memory trade-off (corrected, monotone envelope, 23 points) |
| `tools/run_fes_benchmarks.sh` | WSL benchmark helper script |
| `tools/run_fes_equivalence.sh` | WSL equivalence test helper script |
