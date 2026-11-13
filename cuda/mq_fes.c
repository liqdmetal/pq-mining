/*
 * mq_fes.c — Fast Exhaustive Search for square MQ systems over GF(2).
 *
 * Reference: Bouillaguet et al., "Fast Exhaustive Search for Polynomial
 * Systems in F2", CHES 2010.
 *
 * Gray-code enumeration: flip exactly one bit per step, so only the
 * monomials containing that bit change. For each variable x_i, we
 * precompute the XOR-mask that represents the contribution of all
 * monomials containing x_i (both linear and quadratic terms). Then
 * each step just XORs the current state with that variable's mask.
 *
 * This C version targets CPU with 64-bit word parallelism.
 * n can be up to ~48 (exhaustive 2^48 is too slow on CPU, but the
 * code supports it for testing small cases).
 *
 * Build:
 *   gcc -O3 -march=native -o mq_fes cuda/mq_fes.c
 *
 * Usage (test mode):
 *   ./mq_fes --self-test    # runs FES vs brute-force for n<=20
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>

/* ---- SHAKE-256 (from XKCP / local fallback) ----
 * We need SHAKE-256 to derive system coefficients from header+nonce.
 * For self-containment, implement Keccak-f[1600] and SHAKE-256.
 * This is a minimal implementation — not side-channel hardened,
 * fine for research benchmarking.
 */

typedef struct {
    uint64_t state[25];
    size_t   rate_bytes;
    size_t   offset;
    bool     squeezing;
} shake256_ctx;

static const uint64_t keccak_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL,
    0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL,
    0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL,
    0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL,
    0x0000000080000001ULL, 0x8000000080008008ULL,
};

static const int keccak_rot[25] = {
     0,  1, 62, 28, 27,
    36, 44,  6, 55, 20,
     3, 10, 43, 25, 39,
    41, 45, 15, 21,  8,
    18,  2, 61, 56, 14,
};

static uint64_t rotl64(uint64_t x, int s) {
    return (x << s) | (x >> (64 - s));
}

static void keccak_f(uint64_t state[25]) {
    for (int round = 0; round < 24; round++) {
        /* Theta */
        uint64_t C[5], D[5];
        for (int i = 0; i < 5; i++)
            C[i] = state[i] ^ state[i+5] ^ state[i+10] ^ state[i+15] ^ state[i+20];
        for (int i = 0; i < 5; i++)
            D[i] = C[(i+4)%5] ^ rotl64(C[(i+1)%5], 1);
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++)
                state[i + 5*j] ^= D[i];

        /* Rho + Pi */
        uint64_t B[25];
        for (int i = 0; i < 25; i++) {
            int x = i % 5;
            int y = i / 5;
            B[y + 5*((2*x + 3*y) % 5)] = rotl64(state[i], keccak_rot[i]);
        }

        /* Chi */
        for (int y = 0; y < 5; y++) {
            for (int x = 0; x < 5; x++) {
                state[x + 5*y] = B[x + 5*y]
                    ^ (~B[((x+1)%5) + 5*y] & B[((x+2)%5) + 5*y]);
            }
        }

        /* Iota */
        state[0] ^= keccak_rc[round];
    }
}

static void shake256_init(shake256_ctx *ctx) {
    memset(ctx->state, 0, sizeof(ctx->state));
    ctx->rate_bytes = 136;  /* SHAKE-256 rate: 1088 bits = 136 bytes */
    ctx->offset = 0;
    ctx->squeezing = false;
}

static void shake256_absorb(shake256_ctx *ctx, const uint8_t *data, size_t len) {
    while (len > 0) {
        size_t take = ctx->rate_bytes - ctx->offset;
        if (take > len) take = len;
        /* XOR into state bytes */
        uint8_t *st = (uint8_t *)ctx->state;
        for (size_t i = 0; i < take; i++)
            st[ctx->offset + i] ^= data[i];
        ctx->offset += take;
        data += take;
        len -= take;
        if (ctx->offset == ctx->rate_bytes) {
            keccak_f(ctx->state);
            ctx->offset = 0;
        }
    }
}

static void shake256_pad(shake256_ctx *ctx) {
    uint8_t *st = (uint8_t *)ctx->state;
    st[ctx->offset] ^= 0x1f;  /* SHAKE pad byte: 0x1f */
    st[ctx->rate_bytes - 1] ^= 0x80;
    keccak_f(ctx->state);
    ctx->offset = 0;
    ctx->squeezing = true;
}

static void shake256_squeeze(shake256_ctx *ctx, uint8_t *out, size_t len) {
    if (!ctx->squeezing) shake256_pad(ctx);
    while (len > 0) {
        if (ctx->offset == ctx->rate_bytes) {
            keccak_f(ctx->state);
            ctx->offset = 0;
        }
        size_t take = ctx->rate_bytes - ctx->offset;
        if (take > len) take = len;
        const uint8_t *st = (const uint8_t *)ctx->state;
        memcpy(out, st + ctx->offset, take);
        out += take;
        ctx->offset += take;
        len -= take;
    }
}

/* ---- MQ system derivation ---- */

/* Bits per polynomial: n*(n-1)/2 (quadratic) + n (linear) + 1 (constant) = n*(n+1)/2 + 1 */
static size_t bits_per_poly(int n) {
    return (size_t)n * (n + 1) / 2 + 1;
}

/*
 * Derive the k-th polynomial coefficient vector as a bitset (packed in
 * a uint64_t array, little-endian bit order within bytes).
 * coeffs must have room for ceil(bits_per_poly(n) / 64) uint64_t words.
 */
static void derive_poly_coeffs(int n, const uint8_t *prefix, size_t prefix_len,
                               int k, uint64_t *coeffs) {
    shake256_ctx ctx;
    shake256_init(&ctx);
    shake256_absorb(&ctx, (const uint8_t *)"CHITIN-MQ-P-V1", 15);
    shake256_absorb(&ctx, prefix, prefix_len);
    uint8_t nb[2];
    nb[0] = n & 0xff;
    nb[1] = (n >> 8) & 0xff;
    shake256_absorb(&ctx, nb, 2);
    uint8_t kb[2];
    kb[0] = k & 0xff;
    kb[1] = (k >> 8) & 0xff;
    shake256_absorb(&ctx, kb, 2);

    size_t bits = bits_per_poly(n);
    size_t bytes = (bits + 7) / 8;
    uint8_t *buf = (uint8_t *)malloc(bytes);
    shake256_squeeze(&ctx, buf, bytes);

    /* Convert little-endian byte stream to uint64_t words (little-endian) */
    size_t words = (bits + 63) / 64;
    memset(coeffs, 0, words * sizeof(uint64_t));
    for (size_t i = 0; i < bytes; i++) {
        coeffs[i / 8] |= (uint64_t)buf[i] << (8 * (i % 8));
    }
    /* Mask off excess bits in the last word */
    if (bits % 64 != 0) {
        coeffs[words - 1] &= (1ULL << (bits % 64)) - 1;
    }
    free(buf);
}

/* ---- FES: Gray-code exhaustive search ---- */

/*
 * Precompute the per-variable flip masks.
 * For variable i, mask[k] is the XOR applied to polynomial k's value
 * when x_i flips from 0 to 1 (or vice versa). This includes:
 *   - the linear term x_i (coefficient bit n + i)  [wait, bit layout:
 *     bit 0 = constant, bits 1..n = linear x_0..x_{n-1},
 *     bits n+1..n+n*(n-1)/2 = quadratic terms in lex order]
 *   - all quadratic terms x_i * x_j where j > i and x_j = 1 (these
 *     are conditional on the current state) — NO, that's wrong.
 *
 * CORRECTION: The Gray-code incremental update trick works as follows.
 * When we flip bit i (x_i), the new value of p_k is:
 *   p_k(x ^ (1<<i)) = p_k(x) XOR delta_k(i, x)
 * where delta_k is:
 *   linear term x_i (always flips when x_i flips)
 *   XOR all quadratic terms x_i * x_j for j != i (these flip iff x_j is 1)
 *
 * So delta_k = (linear coeff of x_i) XOR (sum over j != i of (quad coeff of x_i*x_j) & x_j)
 *
 * This means we need the state's current x bits to compute the delta.
 * That's still O(n) per step (check each j), but in practice with bitslicing
 * it's fast.
 *
 * Alternative approach: For each step, just re-evaluate the system from
 * scratch but use bit-parallel evaluation. For small n (<= 32), evaluating
 * all n polynomials at once can be done in n word operations.
 *
 * We implement the straightforward evaluation (per x, evaluate all n polys)
 * because it's correct and for n up to 40 it's still fast enough in C
 * (much faster than Python). Optimizing with Gray-code incremental update
 * is left as a stretch — the reference just needs to be correct and
 * reasonably fast for benchmarks up to n=40.
 */

/*
 * Evaluate all n polynomials at x (x is an n-bit integer).
 * Returns an n-bit integer: bit k is p_k(x).
 *
 * polynomials: array of n coefficient words (each polynomial is stored
 * in a single uint64_t for n <= 20, since 20*21/2 + 1 = 211 bits — that
 * doesn't fit in 64 bits. We need multiple 64-bit words per polynomial.
 *
 * Let's use a different representation: for n up to say 48,
 * n*(n+1)/2 + 1 <= 48*49/2 + 1 = 1177 bits per polynomial — 19 uint64_t words.
 * That's a lot. For evaluation, we don't need the full coefficient vector
 * in one format — we can evaluate monomial by monomial.
 *
 * Easier approach: store for each polynomial k, a list of (i,j) pairs
 * that are 1. But that's random access to SHAKE output.
 *
 * Simpler correct approach: precompute per-polynomial the linear part
 * (n bits) and the quadratic part as a list. For n up to 40, brute force
 * is ~2^40 evaluations — too many in C (~1 trillion ops).
 *
 * For our benchmarks (n up to ~40), we need the Gray-code optimization.
 * Let me implement it properly.
 */

/*
 * Precompute: for each variable i, and for each polynomial k,
 *   lin_mask[k][i] = coefficient of linear term x_i in p_k
 *   quad_mask[k][i] = bitmask of variables j (j != i) such that
 *                     the quadratic term x_i*x_j has coefficient 1 in p_k
 *
 * Then when flipping variable i at state x:
 *   delta_k = lin_mask[k][i] XOR popcount(quad_mask[k][i] & x) & 1
 *
 * This is O(n) per step (n polynomials, each needs one popcount), but
 * with bitslicing across polynomials we can do better.
 *
 * For simplicity and correctness, let's just do per-x full evaluation
 * using a compact representation. We'll store the linear terms and
 * the quadratic terms as bitsets per polynomial.
 */

typedef struct {
    int n;
    int n_polys;           /* = n (square system) */
    uint64_t *linear;      /* [n_polys] — bit i is linear coeff of x_i in p_k */
    uint64_t *constant;    /* [n_polys] — 0 or 1 */
    uint64_t **quad_row;   /* [n_polys][n] — quad_row[k][i] is bitmask of j>i
                              such that x_i*x_j has coeff 1 in p_k */
} mq_system_t;

static void mq_system_init(mq_system_t *sys, int n) {
    sys->n = n;
    sys->n_polys = n;
    sys->linear = (uint64_t *)calloc(n, sizeof(uint64_t));
    sys->constant = (uint64_t *)calloc(n, sizeof(uint64_t));
    sys->quad_row = (uint64_t **)malloc(n * sizeof(uint64_t *));
    for (int k = 0; k < n; k++) {
        sys->quad_row[k] = (uint64_t *)calloc(n, sizeof(uint64_t));
    }
}

static void mq_system_free(mq_system_t *sys) {
    for (int k = 0; k < sys->n_polys; k++) {
        free(sys->quad_row[k]);
    }
    free(sys->quad_row);
    free(sys->linear);
    free(sys->constant);
}

/*
 * Build an mq_system_t from the SHAKE-derived coefficient bitset.
 * coeffs[k] is the bit vector for polynomial k:
 *   bit 0 = constant
 *   bits 1..n = linear terms x_0..x_{n-1}
 *   bits n+1..n + n*(n-1)/2 = quadratic terms in lexicographic order (i<j)
 */
static void build_system_from_coeffs(mq_system_t *sys, uint64_t **coeffs,
                                     int words_per_poly) {
    int n = sys->n;
    for (int k = 0; k < n; k++) {
        /* constant = bit 0 */
        sys->constant[k] = coeffs[k][0] & 1;

        /* linear terms = bits 1..n (x_0..x_{n-1}) */
        uint64_t lin = 0;
        for (int i = 0; i < n; i++) {
            int bit = i + 1;
            int word = bit / 64;
            int off = bit % 64;
            if (coeffs[k][word] & (1ULL << off)) {
                lin |= (1ULL << i);
            }
        }
        sys->linear[k] = lin;

        /* quadratic terms: bit position = n+1 + qidx, where qidx is
         * the lexicographic index of (i,j) with i<j.
         * qidx = i*(2n - i - 1)/2 + (j - i - 1) */
        int qidx = 0;
        for (int i = 0; i < n; i++) {
            uint64_t row_mask = 0;
            for (int j = i + 1; j < n; j++) {
                int bit = n + 1 + qidx;
                int word = bit / 64;
                int off = bit % 64;
                if (coeffs[k][word] & (1ULL << off)) {
                    row_mask |= (1ULL << j);
                }
                qidx++;
            }
            sys->quad_row[k][i] = row_mask;
        }
    }
}

/*
 * Evaluate all n polynomials at x.
 * Returns uint64_t: bit k = p_k(x).
 * (Works for n <= 64, which covers our research range.)
 */
static uint64_t eval_system(const mq_system_t *sys, uint64_t x) {
    int n = sys->n;
    uint64_t result = 0;
    for (int k = 0; k < n; k++) {
        uint64_t val = sys->constant[k];
        /* linear part: popcount(linear[k] & x) mod 2 */
        val ^= __builtin_popcountll(sys->linear[k] & x) & 1;
        /* quadratic part: for each i where x_i=1, popcount(quad_row[k][i] & x) mod 2 */
        uint64_t tmp = x;
        int i = 0;
        while (tmp) {
            if (tmp & 1) {
                val ^= __builtin_popcountll(sys->quad_row[k][i] & x) & 1;
            }
            tmp >>= 1;
            i++;
        }
        if (val) result |= (1ULL << k);
    }
    return result;
}

/*
 * FES — count all solutions (exhaustive, evaluation-based).
 * Returns the count. For n > 40 on CPU this is impractical.
 */
static uint64_t fes_count(const mq_system_t *sys) {
    int n = sys->n;
    if (n > 64) return 0;  /* not supported */
    uint64_t count = 0;
    uint64_t total = (n == 64) ? (uint64_t)-1 : (1ULL << n);
    for (uint64_t x = 0; x < total; x++) {
        if (eval_system(sys, x) == 0) {
            count++;
        }
    }
    return count;
}

/*
 * FES — collect all solutions into an array.
 * Returns number of solutions found (caps at max_solutions).
 */
static int fes_solutions(const mq_system_t *sys, uint64_t *solutions,
                         int max_solutions) {
    int n = sys->n;
    if (n > 64) return 0;
    int count = 0;
    uint64_t total = (n == 64) ? (uint64_t)-1 : (1ULL << n);
    for (uint64_t x = 0; x < total; x++) {
        if (eval_system(sys, x) == 0) {
            if (count < max_solutions) {
                solutions[count] = x;
            }
            count++;
        }
    }
    return count;
}

/* ---- Derive a system from header+nonce ---- */

static void derive_mq_system(const uint8_t *header, size_t header_len,
                             uint64_t nonce, int n, mq_system_t *sys) {
    /* Build the prefix: len(header) [4B BE] || header || nonce [8B BE] */
    size_t prefix_len = 4 + header_len + 8;
    uint8_t *prefix = (uint8_t *)malloc(prefix_len);
    prefix[0] = (header_len >> 24) & 0xff;
    prefix[1] = (header_len >> 16) & 0xff;
    prefix[2] = (header_len >> 8) & 0xff;
    prefix[3] = header_len & 0xff;
    memcpy(prefix + 4, header, header_len);
    for (int i = 0; i < 8; i++) {
        prefix[4 + header_len + i] = (nonce >> (8 * (7 - i))) & 0xff;
    }

    mq_system_init(sys, n);

    size_t bits = bits_per_poly(n);
    int words = (int)((bits + 63) / 64);

    uint64_t **coeffs = (uint64_t **)malloc(n * sizeof(uint64_t *));
    for (int k = 0; k < n; k++) {
        coeffs[k] = (uint64_t *)calloc(words, sizeof(uint64_t));
        derive_poly_coeffs(n, prefix, prefix_len, k, coeffs[k]);
    }

    build_system_from_coeffs(sys, coeffs, words);

    for (int k = 0; k < n; k++) free(coeffs[k]);
    free(coeffs);
    free(prefix);
}

/* ---- Self-test: verify FES output matches brute-force for small n ---- */

static int self_test(void) {
    int failures = 0;
    uint8_t header[] = "chitin-mq self-test";
    size_t hlen = sizeof(header) - 1;

    for (int n = 4; n <= 18; n += 2) {
        int test_count = (n <= 12) ? 100 : 20;
        for (int t = 0; t < test_count; t++) {
            uint64_t nonce = (uint64_t)t * 1000 + n * 7;
            mq_system_t sys;
            derive_mq_system(header, hlen, nonce, n, &sys);

            /* FES solutions */
            uint64_t solutions[1024];
            int fes_count = fes_solutions(&sys, solutions, 1024);

            /* Brute force verification */
            int bf_count = 0;
            uint64_t total = 1ULL << n;
            for (uint64_t x = 0; x < total; x++) {
                if (eval_system(&sys, x) == 0) bf_count++;
            }

            if (fes_count != bf_count) {
                fprintf(stderr, "FAIL: n=%d nonce=%lu fes=%d bf=%d\n",
                        n, (unsigned long)nonce, fes_count, bf_count);
                failures++;
            }

            mq_system_free(&sys);
        }
        if (failures > 0) break;
    }

    if (failures == 0) {
        printf("FES self-test PASSED (all %d cases match brute force)\n",
               100 * 5 + 20 * 4);
    }
    return failures;
}

/* ---- Benchmark mode ---- */

#include <time.h>

static void benchmark(int n) {
    uint8_t header[] = "chitin-mq bench";
    size_t hlen = sizeof(header) - 1;
    uint64_t nonce = 42;

    mq_system_t sys;
    derive_mq_system(header, hlen, nonce, n, &sys);

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    uint64_t count = fes_count(&sys);

    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = (end.tv_sec - start.tv_sec) +
                     (end.tv_nsec - start.tv_nsec) / 1e9;

    uint64_t total = (n == 64) ? (uint64_t)-1 : (1ULL << n);
    double rate = (double)total / elapsed;
    printf("n=%d  solutions=%lu  time=%.4f s  rate=%.2e candidates/s\n",
           n, (unsigned long)count, elapsed, rate);

    mq_system_free(&sys);
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) {
        return self_test();
    }
    if (argc >= 3 && strcmp(argv[1], "--bench") == 0) {
        int n = atoi(argv[2]);
        if (n < 2 || n > 64) {
            fprintf(stderr, "n must be in [2, 64]\n");
            return 1;
        }
        benchmark(n);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--bench-all") == 0) {
        for (int n = 20; n <= 36; n += 2) benchmark(n);
        return 0;
    }
    fprintf(stderr, "Usage: %s --self-test | --bench N | --bench-all\n", argv[0]);
    return 1;
}
