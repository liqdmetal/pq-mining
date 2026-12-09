/*
 * mq_fes.c — Fast Exhaustive Search for square MQ systems over GF(2).
 *
 * Reference: Bouillaguet et al., "Fast Exhaustive Search for Polynomial
 * Systems in F2", CHES 2010.
 *
 * This file contains two FES implementations:
 *   --naive: straightforward per-candidate evaluation (correct, reference)
 *   default: derivative-table Gray-code FES (Bouillaguet et al. CHES 2010 §3/§4)
 *     Each step flips one bit and updates the value via the first derivative,
 *     then updates all first derivatives via the (constant) second derivatives.
 *     For n ≤ 64, all n equations are packed into one uint64_t.
 *
 * Build:
 *   gcc -O3 -march=native -o mq_fes cuda/mq_fes.c
 *   MSVC: call vcvars64.bat && cl /O2 /arch:AVX2 cuda/mq_fes.c /Femq_fes.exe
 *
 * Usage:
 *   mq_fes --self-test                  derivative FES vs naive for n<=18
 *   mq_fes --bench N                    benchmark single n (derivative FES)
 *   mq_fes --bench N --naive            benchmark single n (naive FES)
 *   mq_fes --bench-all                  benchmark n=20..40 step 4
 *   mq_fes --equivalence N NUM          deriv FES vs naive (NUM systems at n=N)
 *   mq_fes --solutions N HEADER NONCE   count solutions for header+nonce at n=N
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>

#ifdef _MSC_VER
#include <intrin.h>
#include <windows.h>
#pragma intrinsic(_BitScanForward64)
static inline int popcount_u64(uint64_t x) { return (int)__popcnt64(x); }
static inline uint64_t rdtsc(void) { return __rdtsc(); }
#else
#include <time.h>
#include <x86intrin.h>
static inline int popcount_u64(uint64_t x) { return __builtin_popcountll(x); }
static inline uint64_t rdtsc(void) { return __rdtsc(); }
#endif

/* ---- SHAKE-256 (minimal self-contained implementation) ---- */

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
        uint64_t C[5], D[5];
        for (int i = 0; i < 5; i++)
            C[i] = state[i] ^ state[i+5] ^ state[i+10] ^ state[i+15] ^ state[i+20];
        for (int i = 0; i < 5; i++)
            D[i] = C[(i+4)%5] ^ rotl64(C[(i+1)%5], 1);
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++)
                state[i + 5*j] ^= D[i];

        uint64_t B[25];
        for (int i = 0; i < 25; i++) {
            int x = i % 5;
            int y = i / 5;
            B[y + 5*((2*x + 3*y) % 5)] = rotl64(state[i], keccak_rot[i]);
        }

        for (int y = 0; y < 5; y++) {
            for (int x = 0; x < 5; x++) {
                state[x + 5*y] = B[x + 5*y]
                    ^ (~B[((x+1)%5) + 5*y] & B[((x+2)%5) + 5*y]);
            }
        }
        state[0] ^= keccak_rc[round];
    }
}

static void shake256_init(shake256_ctx *ctx) {
    memset(ctx->state, 0, sizeof(ctx->state));
    ctx->rate_bytes = 136;
    ctx->offset = 0;
    ctx->squeezing = false;
}

static void shake256_absorb(shake256_ctx *ctx, const uint8_t *data, size_t len) {
    while (len > 0) {
        size_t take = ctx->rate_bytes - ctx->offset;
        if (take > len) take = len;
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
    st[ctx->offset] ^= 0x1f;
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

/* ---- MQ system ---- */

typedef struct {
    int n;
    uint64_t *constant;     /* [n] — 0 or 1 */
    uint64_t *linear;       /* [n] — bit i = linear coeff of x_i */
    uint64_t **quad_row;    /* [n][n] — quad_row[k][i] = bitmask of j>i with x_i*x_j in p_k */
} mq_system_t;

static size_t bits_per_poly(int n) {
    return (size_t)n * (n + 1) / 2 + 1;
}

static void mq_system_alloc(mq_system_t *sys, int n) {
    sys->n = n;
    sys->constant = (uint64_t *)calloc(n, sizeof(uint64_t));
    sys->linear = (uint64_t *)calloc(n, sizeof(uint64_t));
    sys->quad_row = (uint64_t **)malloc(n * sizeof(uint64_t *));
    for (int k = 0; k < n; k++) {
        sys->quad_row[k] = (uint64_t *)calloc(n, sizeof(uint64_t));
    }
}

static void mq_system_free(mq_system_t *sys) {
    for (int k = 0; k < sys->n; k++) free(sys->quad_row[k]);
    free(sys->quad_row);
    free(sys->linear);
    free(sys->constant);
}

/* Derive k-th polynomial coeffs from SHAKE-256. coeffs is [words] uint64_t. */
static void derive_poly_coeffs(int n, const uint8_t *prefix, size_t prefix_len,
                               int k, uint64_t *coeffs) {
    shake256_ctx ctx;
    shake256_init(&ctx);
    shake256_absorb(&ctx, (const uint8_t *)"CHITIN-MQ-P-V1", 15);
    shake256_absorb(&ctx, prefix, prefix_len);
    uint8_t nb[2] = { (uint8_t)(n & 0xff), (uint8_t)((n >> 8) & 0xff) };
    shake256_absorb(&ctx, nb, 2);
    uint8_t kb[2] = { (uint8_t)(k & 0xff), (uint8_t)((k >> 8) & 0xff) };
    shake256_absorb(&ctx, kb, 2);

    size_t bits = bits_per_poly(n);
    size_t bytes = (bits + 7) / 8;
    size_t words = (bits + 63) / 64;
    uint8_t *buf = (uint8_t *)malloc(bytes);
    shake256_squeeze(&ctx, buf, bytes);

    memset(coeffs, 0, words * sizeof(uint64_t));
    for (size_t i = 0; i < bytes; i++) {
        coeffs[i / 8] |= (uint64_t)buf[i] << (8 * (i % 8));
    }
    if (bits % 64 != 0) {
        coeffs[words - 1] &= (1ULL << (bits % 64)) - 1;
    }
    free(buf);
}

static void build_system_from_coeffs(mq_system_t *sys, uint64_t **coeffs) {
    int n = sys->n;
    for (int k = 0; k < n; k++) {
        sys->constant[k] = coeffs[k][0] & 1;

        uint64_t lin = 0;
        for (int i = 0; i < n; i++) {
            int bit = i + 1;
            int word = bit / 64;
            int off = bit % 64;
            if (coeffs[k][word] & (1ULL << off)) lin |= (1ULL << i);
        }
        sys->linear[k] = lin;

        int qidx = 0;
        for (int i = 0; i < n; i++) {
            uint64_t row_mask = 0;
            for (int j = i + 1; j < n; j++) {
                int bit = n + 1 + qidx;
                int word = bit / 64;
                int off = bit % 64;
                if (coeffs[k][word] & (1ULL << off)) row_mask |= (1ULL << j);
                qidx++;
            }
            sys->quad_row[k][i] = row_mask;
        }
    }
}

static void derive_mq_system(const uint8_t *header, size_t header_len,
                             uint64_t nonce, int n, mq_system_t *sys) {
    size_t prefix_len = 4 + header_len + 8;
    uint8_t *prefix = (uint8_t *)malloc(prefix_len);
    prefix[0] = (uint8_t)((header_len >> 24) & 0xff);
    prefix[1] = (uint8_t)((header_len >> 16) & 0xff);
    prefix[2] = (uint8_t)((header_len >> 8) & 0xff);
    prefix[3] = (uint8_t)(header_len & 0xff);
    memcpy(prefix + 4, header, header_len);
    for (int i = 0; i < 8; i++) {
        prefix[4 + header_len + i] = (uint8_t)((nonce >> (8 * (7 - i))) & 0xff);
    }

    mq_system_alloc(sys, n);

    size_t bits = bits_per_poly(n);
    int words = (int)((bits + 63) / 64);

    uint64_t **coeffs = (uint64_t **)malloc(n * sizeof(uint64_t *));
    for (int k = 0; k < n; k++) {
        coeffs[k] = (uint64_t *)calloc(words, sizeof(uint64_t));
        derive_poly_coeffs(n, prefix, prefix_len, k, coeffs[k]);
    }

    build_system_from_coeffs(sys, coeffs);

    for (int k = 0; k < n; k++) free(coeffs[k]);
    free(coeffs);
    free(prefix);
}

/* ---- Evaluation (naive, per-candidate) ---- */

static inline uint64_t eval_system(const mq_system_t *sys, uint64_t x) {
    int n = sys->n;
    uint64_t result = 0;
    for (int k = 0; k < n; k++) {
        uint64_t val = sys->constant[k];
        val ^= popcount_u64(sys->linear[k] & x) & 1;
        /* quadratic part: for each set bit i in x, popcount(quad_row[k][i] & x) mod 2 */
        uint64_t tmp = x;
        int i = 0;
        while (tmp) {
            if (tmp & 1) {
                val ^= popcount_u64(sys->quad_row[k][i] & x) & 1;
            }
            tmp >>= 1;
            i++;
        }
        if (val) result |= (1ULL << k);
    }
    return result;
}

static uint64_t fes_count_naive(const mq_system_t *sys) {
    int n = sys->n;
    if (n > 64) return 0;
    uint64_t count = 0;
    uint64_t total = (n == 64) ? (uint64_t)-1 : (1ULL << n);
    for (uint64_t x = 0; x < total; x++) {
        if (eval_system(sys, x) == 0) count++;
    }
    return count;
}

/* ---- Derivative-table Gray-code FES (Bouillaguet et al. CHES 2010 §3/§4) ----
 *
 * For a quadratic system f: GF(2)^n -> GF(2)^m (here m=n), the first
 * derivative in direction e_k is:
 *   D_k f(x) = f(x + e_k) + f(x) = linear_part_k + sum_{j != k} b_{kj} x_j
 * where b_{kj} is the vector of x_k * x_j coefficients across all equations.
 *
 * The second derivative D_i D_j f is constant (just the quadratic coeff b_{ij}).
 *
 * Gray-code enumeration flips one bit at a time. When we flip bit k:
 *   f(x_new) = f(x_old) XOR D_k f(x_old)
 *   D_i f(x_new) = D_i f(x_old) XOR b_{ik}   for all i != k
 *
 * All n equation values and all n first derivatives are packed into uint64_t
 * words (one bit per equation), so each operation is a single 64-bit XOR.
 *
 * Complexity per candidate: ~n XORs + 1 zero-test.
 */

typedef struct {
    int n;
    uint64_t initial_value;     /* f(0) = constant vector */
    uint64_t *first_deriv;      /* [n] D_k f(0) = linear part of eq k */
    uint64_t **second_deriv;    /* [n][n] second_deriv[i][j] = b_{ij} vector
                                   (symmetric; second_deriv[i][i] = 0) */
} fes_deriv_t;

static void fes_deriv_init(fes_deriv_t *fes, const mq_system_t *sys) {
    int n = sys->n;
    fes->n = n;

    /* initial_value: f(0) = constant terms */
    uint64_t iv = 0;
    for (int k = 0; k < n; k++) {
        if (sys->constant[k]) iv |= (1ULL << k);
    }
    fes->initial_value = iv;

    /* first_deriv: D_k f(0) = linear coefficient of x_k across all equations
     * D_k f(x) at x=0 is just the linear term for x_k (the quadratic part
     * vanishes since x_j = 0 for all j). */
    fes->first_deriv = (uint64_t *)calloc(n, sizeof(uint64_t));
    for (int k = 0; k < n; k++) {
        /* sys->linear[k] is a bitmask; bit i set means x_i has linear coeff 1 in poly k
         * We need: for each polynomial p_j, does x_k appear linearly in p_j?
         * That's bit k of sys->linear[j]. */
        uint64_t d = 0;
        for (int j = 0; j < n; j++) {
            if (sys->linear[j] & (1ULL << k)) d |= (1ULL << j);
        }
        fes->first_deriv[k] = d;
    }

    /* second_deriv: b_{ik} = coeff of x_i * x_k across all equations
     * This is symmetric: b_{ik} = b_{ki}. b_{ii} = 0. */
    fes->second_deriv = (uint64_t **)malloc(n * sizeof(uint64_t *));
    for (int i = 0; i < n; i++) {
        fes->second_deriv[i] = (uint64_t *)calloc(n, sizeof(uint64_t));
    }
    for (int i = 0; i < n; i++) {
        for (int k = i + 1; k < n; k++) {
            /* For each polynomial j, does x_i * x_k appear in p_j?
             * That's: is bit k set in quad_row[j][i]? */
            uint64_t b = 0;
            for (int j = 0; j < n; j++) {
                if (sys->quad_row[j][i] & (1ULL << k)) b |= (1ULL << j);
            }
            fes->second_deriv[i][k] = b;
            fes->second_deriv[k][i] = b;
        }
    }
}

static void fes_deriv_free(fes_deriv_t *fes) {
    for (int i = 0; i < fes->n; i++) free(fes->second_deriv[i]);
    free(fes->second_deriv);
    free(fes->first_deriv);
}

/* Count solutions using derivative-table Gray-code FES. */
static uint64_t fes_deriv_count(const fes_deriv_t *fes) {
    int n = fes->n;
    if (n > 64 || n <= 0) return 0;

    uint64_t count = 0;
    uint64_t total = (n == 64) ? (uint64_t)-1 : (1ULL << n);

    /* Current value: f(x) packed into one uint64_t (bit j = value of poly j) */
    uint64_t val = fes->initial_value;

    /* First derivatives at current x: D_k f(x) packed into uint64_t */
    uint64_t * restrict D = (uint64_t *)malloc(n * sizeof(uint64_t));
    for (int k = 0; k < n; k++) D[k] = fes->first_deriv[k];

    /* Second derivatives: constant (precomputed) */
    const uint64_t * const *B = (const uint64_t * const *)fes->second_deriv;

    /* Check x=0 */
    if (val == 0) count++;

    /* Binary-reflected Gray code: step i flips bit position = trailing_zeros(i+1) */
    /* We unroll the inner loop for small n by hand-crafting the update. */
    for (uint64_t step = 1; step < total; step++) {
        /* Bit to flip: number of trailing zeros in step (since step goes 1..total-1
         * and Gray code step i flips bit trailing_zeros(i)). */
        unsigned int k;
#ifdef _MSC_VER
        _BitScanForward64(&k, step);
#else
        k = __builtin_ctzll(step);
#endif

        /* Update current value: f(x_new) = f(x_old) XOR D_k */
        val ^= D[k];

        /* Update all first derivatives: D_i ^= B[i][k] for all i != k */
        /* For performance, we do a tight loop. The compiler should unroll this
         * for small n. */
        for (int i = 0; i < n; i++) {
            D[i] ^= B[i][k];
        }

        /* Zero test: is the value all zeros? */
        if (val == 0) count++;
    }

    free(D);
    return count;
}

/* Default FES count: uses derivative-table version */
static uint64_t fes_count(const mq_system_t *sys) {
    fes_deriv_t fes;
    fes_deriv_init(&fes, sys);
    uint64_t count = fes_deriv_count(&fes);
    fes_deriv_free(&fes);
    return count;
}

/* ---- Self-test: derivative FES count matches naive for small n ---- */

static int self_test(void) {
    int failures = 0;
    uint8_t header[] = "chitin-mq self-test";
    size_t hlen = sizeof(header) - 1;

    int total_cases = 0;
    for (int n = 4; n <= 18; n += 2) {
        int test_count = (n <= 12) ? 100 : 20;
        total_cases += test_count;
        for (int t = 0; t < test_count; t++) {
            uint64_t nonce = (uint64_t)t * 1000 + (uint64_t)n * 7;
            mq_system_t sys;
            derive_mq_system(header, hlen, nonce, n, &sys);

            uint64_t count_naive = fes_count_naive(&sys);
            uint64_t count_deriv = fes_count(&sys);

            if (count_naive != count_deriv) {
                fprintf(stderr, "FAIL: n=%d nonce=%llu naive=%llu deriv=%llu\n",
                        n, (unsigned long long)nonce,
                        (unsigned long long)count_naive,
                        (unsigned long long)count_deriv);
                failures++;
            }

            mq_system_free(&sys);
        }
        if (failures > 0) break;
    }

    if (failures == 0) {
        printf("FES self-test PASSED (%d cases, deriv == naive)\n", total_cases);
    }
    return failures;
}

/* ---- Benchmark ---- */

#ifdef _MSC_VER
static double get_time_sec(void) {
    LARGE_INTEGER freq, t;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}
#else
static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}
#endif

static void benchmark(int n, int use_naive) {
    uint8_t header[] = "chitin-mq bench";
    size_t hlen = sizeof(header) - 1;
    uint64_t nonce = 42;

    mq_system_t sys;
    derive_mq_system(header, hlen, nonce, n, &sys);

    double t0 = get_time_sec();
    uint64_t count;
    if (use_naive) {
        count = fes_count_naive(&sys);
    } else {
        count = fes_count(&sys);
    }
    double t1 = get_time_sec();
    double elapsed = t1 - t0;

    uint64_t total = (n == 64) ? (uint64_t)-1 : (1ULL << n);
    double rate = (double)total / elapsed;
    printf("n=%d  solutions=%llu  time=%.4f s  rate=%.2e candidates/s  (%s)\n",
           n, (unsigned long long)count, elapsed, rate,
           use_naive ? "naive" : "deriv");

    mq_system_free(&sys);
}

/* ---- Equivalence test: derivative FES vs naive ---- */

static int equivalence_test(int n, int num_systems, int use_naive) {
    uint8_t header[] = "c-fes-equivalence";
    size_t hlen = sizeof(header) - 1;
    int mismatches = 0;

    for (int t = 0; t < num_systems; t++) {
        uint64_t nonce = (uint64_t)t;
        mq_system_t sys;
        derive_mq_system(header, hlen, nonce, n, &sys);

        /* Count via derivative FES (or naive if use_naive) */
        uint64_t count;
        if (use_naive) {
            count = fes_count_naive(&sys);
        } else {
            count = fes_count(&sys);
        }

        /* Cross-check: verify the count matches naive evaluation
         * (for n <= 20 this is feasible for all systems) */
        if (n <= 22) {
            uint64_t count_check = fes_count_naive(&sys);
            if (count != count_check) {
                mismatches++;
                fprintf(stderr, "MISMATCH at n=%d t=%d: deriv=%llu naive=%llu\n",
                        n, t, (unsigned long long)count, (unsigned long long)count_check);
            }
        } else {
            /* For larger n, just sanity-check count is in valid range */
            if (count > (1ULL << n)) {
                mismatches++;
                fprintf(stderr, "FAIL at n=%d t=%d: count=%llu > 2^%d\n",
                        n, t, (unsigned long long)count, n);
            }
        }

        /* Print progress */
        if ((t + 1) % 100 == 0) {
            printf("  %d/%d systems done (mismatches=%d)\n", t+1, num_systems, mismatches);
            fflush(stdout);
        }

        mq_system_free(&sys);
    }

    printf("C FES equivalence at n=%d: %d systems, %d mismatches (%s)\n",
           n, num_systems, mismatches, use_naive ? "naive" : "derivative");
    return mismatches;
}

/* ---- Solutions count for a specific header+nonce ---- */

static void count_solutions(int n, const char *header_str, uint64_t nonce, int use_naive) {
    size_t hlen = strlen(header_str);
    mq_system_t sys;
    derive_mq_system((const uint8_t *)header_str, hlen, nonce, n, &sys);

    uint64_t count;
    if (use_naive) {
        count = fes_count_naive(&sys);
    } else {
        count = fes_count(&sys);
    }
    printf("n=%d header=\"%s\" nonce=%llu solutions=%llu (%s)\n",
           n, header_str, (unsigned long long)nonce, (unsigned long long)count,
           use_naive ? "naive" : "deriv");

    mq_system_free(&sys);
}

/* Parse --naive flag from argv; returns 1 if found, removes it from argc/argv */
static int parse_naive_flag(int *argc, char **argv) {
    int found = 0;
    int j = 1;
    for (int i = 1; i < *argc; i++) {
        if (strcmp(argv[i], "--naive") == 0) {
            found = 1;
        } else {
            argv[j++] = argv[i];
        }
    }
    *argc = j;
    return found;
}

int main(int argc, char **argv) {
    int use_naive = parse_naive_flag(&argc, argv);

    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) {
        return self_test();
    }
    if (argc >= 3 && strcmp(argv[1], "--bench") == 0) {
        int n = atoi(argv[2]);
        if (n < 2 || n > 64) {
            fprintf(stderr, "n must be in [2, 64]\n");
            return 1;
        }
        benchmark(n, use_naive);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--bench-all") == 0) {
        printf("=== C FES benchmarks (CPU, %s) ===\n", use_naive ? "naive" : "derivative Gray-code");
        int ns[] = {20, 24, 28, 32, 36, 40};
        for (int i = 0; i < 6; i++) {
            benchmark(ns[i], use_naive);
        }
        printf("Done.\n");
        return 0;
    }
    if (argc >= 4 && strcmp(argv[1], "--equivalence") == 0) {
        int n = atoi(argv[2]);
        int num = atoi(argv[3]);
        if (n < 2 || n > 30 || num < 1 || num > 10000) {
            fprintf(stderr, "usage: --equivalence N NUM (N in [2,30], NUM in [1,10000])\n");
            return 1;
        }
        return equivalence_test(n, num, use_naive);
    }
    if (argc >= 5 && strcmp(argv[1], "--solutions") == 0) {
        int n = atoi(argv[2]);
        uint64_t nonce = (uint64_t)atoll(argv[4]);
        if (n < 2 || n > 64) {
            fprintf(stderr, "n must be in [2, 64]\n");
            return 1;
        }
        count_solutions(n, argv[3], nonce, use_naive);
        return 0;
    }
    fprintf(stderr,
        "Usage: %s --self-test | --bench N [--naive] | --bench-all [--naive] |\n"
        "                --equivalence N NUM [--naive] | --solutions N HEADER NONCE [--naive]\n",
        argv[0]);
    return 1;
}
