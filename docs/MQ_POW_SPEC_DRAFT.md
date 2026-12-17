# Chitin-MQ — a multivariate-quadratic PoW comparison profile (research draft v0.1)

Author: research wing (Claude Code session), 2026-11-13. Research only. Nothing here is consensus,
deployed, or a security claim.

## 0. Why this exists

Chitin-PoW v2 (`C:\REPOS\pq-mining`, `docs/POW_SPEC.md`) rests on bounded-weight partial syndrome
decoding. Its weak point is the *attack model*, not the code: the 82.45-bit two-list MITM figure is an
upper bound, and a structured bounded-weight attack could beat it. Chitin-MQ is a **control
experiment**: a PoW whose per-attempt hardness is square MQ over GF(2), a problem with decades of
solver literature (exhaustive search, crossbred, polynomial method). The goal is a side-by-side
comparison, not a replacement decision.

Geometric reading (the origin of the idea): each quadratic polynomial is a curved hypersurface in
GF(2)^n; a valid share is a point where all n of them intersect. Chitin is the linear (hyperplane)
version of the same picture.

## 1. Why not "match t of m equations" (the obvious design) — rejected

Retargeting by "satisfy the first t equations" makes the system **underdetermined** when t ≪ n.
Underdetermined MQ over GF(2) gets polynomial-time or sharply cheaper attacks once n grows past
~t²/2 (Kipnis–Patarin–Goubin; Thomae–Wolf). Partial-match retargeting therefore silently collapses
hardness at low difficulty. Do not implement it except as a negative test documenting the collapse.

## 2. Construction (square system + hash target)

Parameters (consensus):

```
n         = number of variables = number of equations (square system); research range 28..48
envelope  = 2..128 -- the n the code ACCEPTS. This is NOT the research range and it is
            the WIDER of the two: 28..48 is the span the parameters were chosen to be
            measured over, 2..128 is the span consensus must agree on before it can
            refuse a share at all. A reader who takes the research range for the
            envelope will refuse systems the chain accepts and accept none it does.
            Enforced in three places (`MQParams.__post_init__`,
            `_params_are_canonical`, `derive_system`), pinned by
            `tests/test_the_consensus_n_envelope_is_pinned_by_value.py`.
target    = 256-bit hash target, retargetable (fine-grained, like a hash PoW)
```

Instance per (header, nonce): m = n quadratic polynomials p_1..p_n over GF(2) in x_1..x_n.
Each p_k has coefficient bits for monomials x_i·x_j (i<j), x_i, and a constant
(over GF(2), x_i² = x_i, so squares fold into linear terms):
`n(n-1)/2 + n + 1` bits per polynomial, expanded with SHAKE-256:

```
prefix   = len(header) [4B BE] || header || nonce [8B BE]       # same binding as Chitin verifier
coeffs_k = SHAKE-256("CHITIN-MQ-P-V1" || prefix || n [2B BE] || k [2B BE])  -> ceil(bits/8) bytes
```
Bit order: little-endian within the stream, counted from bit 0. The three coefficient
groups occupy, in ascending bit order: the constant term (bit 0), then the linear terms
x_0..x_{n-1} (bits 1..n), then the quadratic monomials x_i*x_j with i<j in lexicographic
order (bits n+1..n(n+1)/2). Pin it in golden vectors;
`tests/test_the_coefficient_layout_is_stated_in_the_order_the_code_reads_it.py` derives
this layout from the code by value and reddens if this sentence moves.

Share: `(header, nonce, x)` with x ∈ GF(2)^n packed as an n-bit integer.

**Verifier accepts iff**
1. header non-empty bytes; nonce uint64 (bool/float rejected — fail closed, no exceptions escape);
   x an int in [0, 2^n).
2. p_k(x) = 0 for every k = 1..n (instance re-derived from header+nonce, never supplied by miner).
3. `SHA3-256("CHITIN-MQ-T-V1" || prefix || x [ceil(n/8)B BE]) < target`.

**The target hash is not domain-separated by `n`.** `n` enters this hash only as the
width `ceil(n/8)` of the packed `x`, never as its own field, so two profile sizes in
the same width group hash identically for the same `x`: MEASURED 2026-12-13, `n=12`
and `n=16` (2 bytes) give `cfdc3f17de8178f6...`, and `n=28` and `n=32` (4 bytes) give
`91479beed1245321bb...`, both for the same header/nonce/`x`. This is intended, and
it is not a way to reuse work, because the equations a miner must solve ARE `n`-bound:
the coefficient expansion puts `n` in its seed bytes, so an `n=28` solution does not
satisfy an `n=32` system. State the two surfaces apart -- the retargeting hash binds
the width, the instance binds `n` -- because a reader who assumes the hash carries `n`
will misread what the difficulty knob is anchored to. Pinned by
`tests/test_the_target_hash_construction_is_pinned_by_value.py`, whose golden digests
come from an independent re-implementation of this sentence rather than from the
function under test.

Honest mining: pick nonce → solve the square system (expected ~1 solution, Poisson(1); ~37% of
nonces have none) → test each solution against the hash target. Expected work ≈ (2^256/target) ×
cost_solve(n). n fixes the indivisible unit of work; target gives 1-bit-granular retargeting.

Both parenthesised numbers are MEASURED, not assumed. Over 400 consecutive nonces at n=12 with
the reference solver (`pqmine/mq/solve_ref.py`): 150 nonces had no solution = **37.50%**
(Poisson(1) predicts 36.79%), mean **0.9450** solutions (predicts 1.000), histogram
`0:150 1:156 2:69 3:17 4:7 5:1`. At n=16 over 80 nonces: 35.0% empty, mean 1.0750.

So the number of solver RUNS per accepted share is `1/mean`, not `1/(1-p0)`: **1.0582** at
n=12 (mean 0.9450) and **0.9302** at n=16 (mean 1.0750). `1/(1-p0)` is the right constant
only if a run returns at most one solution, and the histogram two lines above this sentence
contradicts that: **94 of 400 nonces (23.5%) return two or more**, and the miner tests EVERY
solution a run returns, so a run that yields two candidates has already bought two shares'
worth of trials. The `1.59` this paragraph used to state was not what its own inputs give
either -- p0 = 150/400 = 0.375, so `1/(1-p0)` = **1.6**, and 1.59 comes from rounding p0 to
0.37 first. Both the formula and its arithmetic were wrong, and the printed histogram was
the disproof of both.
`tests/test_the_miner_cost_claims_are_measured_not_asserted.py` re-derives these and reddens if
the distribution moves.

Verification cost: n polynomial evaluations ≈ n·(n²/2) AND/XOR bit ops; bitsliced, microseconds.

## 3. Deliverables (implementation task)

In `C:\REPOS\pq-mining` on a new local branch `research/chitin-mq` (commit locally, never push):

1. `pqmine/mq/verifier.py` — the rule above; mirror the fail-closed style of `pqmine/verifier.py`.
2. `pqmine/mq/instance.py` — `derive_system(header, nonce, n)`; polynomials as bitsets.
3. `pqmine/mq/solve_ref.py` — pure-Python brute force for n ≤ 20 (correctness oracle).
4. `cuda/mq_fes.c` (C, -O3) — fast exhaustive search with Gray-code enumeration
   (Bouillaguet et al., "Fast Exhaustive Search for Polynomial Systems in F2", CHES 2010):
   all solutions of a square system, n up to 48; cross-checked against solve_ref for n ≤ 20.
   Stretch: `cuda/mq_fes.cu` GPU version (RTX 5080 on this box; respect the nvidia-smi idle gate
   util<5% AND mem<3000 MiB before any bench).
5. `pqmine/mq/attack_cost.py` — symbolic cost table per n: exhaustive/FES (~log2(n)·2^n bit ops),
   crossbred (Joux–Vitse) estimate with cited formula or MQEstimator reference, polynomial-method
   asymptotics (Lokshtanov et al. 2017; Dinur 2021) labelled as asymptotic/impractical, and Grover
   (2^(n/2) oracle calls, labelled as a query model). Every formula cites its source; anything
   unverified is labelled unverified.
6. `tests/test_mq_*.py` — at least: golden vectors (n=16, 20, 24; 5 header/nonce pairs each, fixed
   in `tests/mq_golden_vectors.json`), adversarial verifier tests (wrong nonce replay, x out of
   range, bool/float/str inputs, empty header, solution of a *different* nonce's system, hash target
   boundary off-by-one), FES≡brute-force equivalence, and the rejected partial-match design shown to
   collapse at toy scale (§1) as a documented negative result.
7. `docs/MQ_POW_COMPARISON.md` — side-by-side with Chitin v2 at the recommended profile:
   verifier cost (measured µs), honest miner throughput CPU vs GPU (measured, with hardware named),
   GPU/CPU ratio, best-known-attack margin over honest work, quantum query model, maturity of the
   hardness literature, failure modes. Numbers first, tables over prose; every number backed by a
   log/CSV in `logs/mq/`.

## 4. Acceptance gates

- `python -m pytest tests/ -q` green (existing Chitin tests untouched and still green).
- FES output byte-identical to brute force on ≥ 1000 random systems, n ≤ 20.
- Golden vectors reproduce from a clean checkout.
- Comparison doc contains only measured or cited numbers; no "secure"/"quantum-proof" claims.
- No change to Chitin consensus files (`pqmine/verifier.py`, `docs/POW_SPEC.md`, golden vectors).

## 5. Open questions for the reviewer (argon)

- Does the hash-target layer let a miner amortize: e.g. solve related systems for nonce, nonce+1
  faster than independently? **Answered for the shared-instance question, and only that one.**
  MEASURED 2026-12-12 over 200 adjacent-nonce pairs at n=12 and 200 at n=16: coefficient-bit
  agreement 49.913% / 49.943% (independent = 50%), **0 of 4,800 and 0 of 3,200 polynomials
  bit-identical**, and 0 shared solutions over 100 pairs at each size. SHAKE re-derivation per
  nonce means a miner is never handed a *related* system, so there is no shared coefficient set
  to reuse and the "solve nonce+1 from nonce" shortcut this question worried about does not
  exist. It does NOT prove that no algorithm amortizes two independent MQ instances — that is a
  statement about the state of the art, not about this derivation — and this doc does not make
  it. Control: a nonce-blind derivation (the defect shape) measures 100% agreement and shares
  every solution. Pinned by `test_adjacent_nonces_share_no_instance_structure` in the same file.
- Is n ≈ 40 (≈2^40 bit-op unit) the right granularity for a 10 blocks/s GHOSTDAG? Report time per
  solve on the 5080 and on CPU.
- GPU advantage for FES is expected to be large; quantify it against Chitin's projected 7.9–16.3× chip ratio (docs/POW_SPEC.md §6 — synthetic per-unit extrapolation, not a whole-chip measurement).
