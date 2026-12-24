/* ==========================================================================
 * TRADITIONAL OPTIMIZED: ENDPOINT-AWARE BRANCH & BOUND (DFS)
 * ==========================================================================
 *
 * Overview:
 *   An enhanced version of the classical depth-first backtracking solver
 *   that fixes BOTH endpoints of the ruler before searching for inner marks.
 *   This allows pruning branches much earlier than the standard solver.
 *
 * Key Insight:
 *   The standard DFS (solve_golomb in solver.c) places marks left-to-right
 *   and only checks whether pos[n-1] == L at the deepest recursion level.
 *   It "discovers" the endpoint distance only when all marks are placed.
 *
 *   This optimized version fixes pos[0] = 0 and pos[n-1] = L from the
 *   start. For every candidate inner position `next`, it IMMEDIATELY checks
 *   the distance to L (i.e., L - next). If that distance already exists in
 *   the bitset, the candidate is rejected without descending further.
 *
 * Result:
 *   The endpoint-aware pruning eliminates large subtrees early, yielding
 *   a 3-4x speedup over the standard DFS for the same search space.
 *   The solver remains exact (complete and correct).
 *
 * Complexity:
 *   Worst-case exponential (exhaustive search over all mark placements),
 *   but the constant factor is significantly reduced by early pruning.
 *
 * SIMD/ASM (2026-09-29):
 *   -af/-an/-e now apply here too, not just to -mp's solver.c: the
 *   "check all distances to previously placed left marks" loop batches
 *   8 distances at once via the same test_any_dup8 dispatch solver.c
 *   uses (FASM/NASM/AVX2-gather), once depth >= 8. Measured gain is
 *   modest and consistent with solver.c's own SIMD gain (~10-15%, e.g.
 *   n=14 -to -mp -b: 26.6s -> -to -mp -b -af: 24.1s) -- it does NOT
 *   close the larger gap to -mp -b -af (20.7s), which comes mainly from
 *   -mp's LUT-guided candidate ordering (closest to the known (second,
 *   third) pair first) that this endpoint-aware -mp path does not have;
 *   see BENCHMARKS.md.
 * ========================================================================== */

#include "golomb.h"
#include "choose.h"
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Bitset manipulation helpers for the distance tracking bitset. */
static inline void set_bit(uint64_t *bs, int idx) { bs[idx >> 6] |= 1ULL << (idx & 63); }
static inline void clr_bit(uint64_t *bs, int idx) { bs[idx >> 6] &= ~(1ULL << (idx & 63)); }
static inline int  test_bit(const uint64_t *bs, int idx) { return (bs[idx >> 6] >> (idx & 63)) & 1ULL; }

/* ==================== Optional SIMD/ASM 8-at-a-time duplicate check ====================
 * Shared with solver.c's -mp path (same weak-symbol convention: an absent
 * ASM object leaves the pointer NULL and the C gather fallback is used).
 * -af/-an/-e are parsed in main.c independently of which solver is chosen,
 * so they apply here exactly as they do for -mp -- no new CLI flags needed. */
extern int test_any_dup8_avx2_asm(const uint64_t *bs, const int *dist8)
        __attribute__((weak));  /* -af: FASM unrolled scalar */
extern int test_any_dup8_avx2_nasm(const uint64_t *bs, const int *dist8)
        __attribute__((weak));  /* -an: NASM AVX2 gather */
extern int test_any_dup8_avx2_gather(const uint64_t *bs, const int *dist8)
        __attribute__((weak));  /* C AVX2 gather (default when SIMD is on) */
extern bool g_use_asm_fasm;  /* -af flag, set in main.c */
extern bool g_use_asm_nasm;  /* -an flag, set in main.c */

/* Priority matches solver.c's test_any_dup8: ASM FASM > ASM NASM > C AVX2
 * gather > scalar. Returns 1 if ANY of the 8 distances already exists. */
static inline int test_any_dup8_to(const uint64_t *bs, const int *dist8)
{
    if (g_use_asm_fasm && test_any_dup8_avx2_asm)
        return test_any_dup8_avx2_asm(bs, dist8);
    if (g_use_asm_nasm && test_any_dup8_avx2_nasm)
        return test_any_dup8_avx2_nasm(bs, dist8);
    if (g_use_simd && test_any_dup8_avx2_gather)
        return test_any_dup8_avx2_gather(bs, dist8);
    for (int i = 0; i < 8; ++i)
        if (test_bit(bs, dist8[i])) return 1;
    return 0;
}

/* Build proven optimal Golomb ruler lower-bound table OGR(k) for k < n.
 * Only rulers of strictly fewer marks (k < n) are queried for pruning bounds;
 * fall back to the triangular bound (k-1)*k/2 when outside the LUT. */
static void init_ogr_bounds_to(int n, int *ogr)
{
    ogr[0] = 0;
    ogr[1] = 0;
    for (int m = 2; m < MAX_MARKS; ++m) {
        const ruler_t *r = (m < n) ? lut_lookup_by_marks(m) : NULL;
        ogr[m] = r ? r->length : (m - 1) * m / 2;
    }
}

/* Lower bound on the length of a segment holding m marks when the small
 * distances in `mask` are already used (choose table, see choose.h).  Only
 * segments with fewer marks than the ruler itself are looked up. */
static inline int seg_bound(const uint8_t *ch, const int *ogr, int n, int m, unsigned mask)
{
    int v = ogr[m];
    if (m >= 2 && m <= CHOOSE_MAX_M && m < n) {
        const int c = ch[((size_t)m << CHOOSE_BITS) | mask];
        if (c > v) v = c;
    }
    return v;
}

/* Mirror symmetry via the middle mark: largest gap allowed for mark index d
 * placed after x.  With h = (n-1)/2, no mark can sit exactly at L/2 (the
 * distance L/2 would occur twice), so one of the two mirror images has
 *   n odd:   pos[h] <= (L-1)/2
 *   n even:  pos[h] + pos[h+1] < L, hence also pos[h] <= (L-1)/2
 * (equality in the sum would again repeat a distance).  Marks before h leave
 * room for the marks up to h.  This cuts at the first levels, unlike the
 * former "first gap < last gap" rule. */
static inline int mid_gap_limit(int n, int L, int d, int x, const int *ogr)
{
    const int h = (n - 1) / 2;
    if (d <= h) return (L - 1) / 2 - ogr[h - d + 1] - x;
    if (!(n & 1) && d == h + 1) return L - 1 - 2 * x;
    return L;
}

#define BW 2
#include "bits_dfs.h"
#define BW 3
#include "bits_dfs.h"
#define BW 4
#include "bits_dfs.h"
#define BW 5
#include "bits_dfs.h"
#define BW 6
#include "bits_dfs.h"
#define BW 10
#include "bits_dfs.h"

/* Bit-parallel DFS with the narrowest masks that hold L (L <= 639). */
static bool dfs_bits(int depth, int n, int L, int *pos, const int *ogr, const uint8_t *ch,
                     bool mirror, volatile int *found_flag, long long *count)
{
    switch (L >> 6) {
        case 0: case 1: return dfs_bits_w2(depth, n, L, pos, ogr, ch, mirror, found_flag, count);
        case 2: return dfs_bits_w3(depth, n, L, pos, ogr, ch, mirror, found_flag, count);
        case 3: return dfs_bits_w4(depth, n, L, pos, ogr, ch, mirror, found_flag, count);
        case 4: return dfs_bits_w5(depth, n, L, pos, ogr, ch, mirror, found_flag, count);
        case 5: return dfs_bits_w6(depth, n, L, pos, ogr, ch, mirror, found_flag, count);
        default: return dfs_bits_w10(depth, n, L, pos, ogr, ch, mirror, found_flag, count);
    }
}

/* Of the two mirror images, report the one whose first gap is smaller. */
static void set_result(ruler_t *out, const int *pos, int n, int L)
{
    const bool flip = n > 2 && pos[1] > L - pos[n - 2];
    out->marks = n;
    out->length = L;
    for (int i = 0; i < n; ++i)
        out->pos[i] = flip ? L - pos[n - 1 - i] : pos[i];
}

/* ---------------------------------------------------------------------------
 * dfs_endpoint -- Recursive DFS that places inner marks (indices 1..n-2).
 *
 * Preconditions:
 *   - pos[0] = 0 and pos[n-1] = L are already fixed.
 *   - The distance L (between the two endpoints) is already set in dist_bs.
 *   - Marks are placed in ascending order: pos[depth] > pos[depth-1].
 *
 * For each candidate position `next`:
 *   1. Check the gap to the previous mark (quick scalar test).
 *   2. Check the distance to the FIXED endpoint: d_end = L - next.
 *      This is the key optimization -- it prunes branches that would only
 *      fail much later in the standard solver.
 *   3. Check all distances to previously placed left-side marks.
 *   4. Check for intra-step collision (a left distance equals d_end).
 *   5. If all checks pass, commit distances and recurse.
 * --------------------------------------------------------------------------- */
bool dfs_endpoint_from_state(int depth, int n, int L,
                             int *pos, uint64_t *dist_bs, bool verbose)
{
    /* All inner marks placed -> the ruler is complete and valid. */
    if (depth == n - 1) {
        return true;
    }

    int last = pos[depth - 1];

    /* Upper bound for `next`: after placing it, we still need (n-2-depth)
     * more inner marks plus the endpoint L, with distinct positive gaps. */
    int rem = n - 1 - depth;
    int max_next = L - rem * (rem + 1) / 2;

    /* Symmetry break on the first inner mark (same as standard solver):
     * the second mark is limited to at most L/2. */
    if (depth == 1) {
        int limit = L / 2;
        if (limit < last + 1) limit = last + 1;
        if (max_next > limit) max_next = limit;
    }

    int new_dists[MAX_MARKS]; /* Temporary storage for distances from `next` */

    for (int next = last + 1; next <= max_next; ++next) {
        /* Quick check: distance to immediate predecessor. */
        int gap = next - last;
        if (test_bit(dist_bs, gap))
            continue;

        /* ENDPOINT-AWARE PRUNING: immediately check distance to the fixed
         * right endpoint L. This is what makes this solver faster. */
        int d_end = L - next;
        if (test_bit(dist_bs, d_end))
            continue;

        /* Check all distances from `next` to previously placed left marks.
         * SIMD/ASM path checks 8 at once when available and depth is large
         * enough to amortize the batch setup (mirrors solver.c's -mp path). */
        for (int i = 0; i < depth; ++i)
            new_dists[i] = next - pos[i];

        bool ok = true;
        {
            int i = 0;
            if (g_use_simd && depth >= 8) {
                for (; i + 8 <= depth; i += 8) {
                    if (test_any_dup8_to(dist_bs, &new_dists[i])) { ok = false; break; }
                }
            }
            if (ok) {
                for (; i < depth; ++i) {
                    if (test_bit(dist_bs, new_dists[i])) { ok = false; break; }
                }
            }
        }
        if (!ok)
            continue;

        /* Intra-step collision: a left-side distance might equal d_end.
         * These distances are being added in the same step, so the bitset
         * doesn't catch this -- we must check explicitly. */
        bool clash = false;
        for (int i = 0; i < depth; ++i) {
            if (new_dists[i] == d_end) { clash = true; break; }
        }
        if (clash)
            continue;

        /* Commit: set all new distances (left-side + endpoint). */
        pos[depth] = next;
        for (int i = 0; i < depth; ++i)
            set_bit(dist_bs, new_dists[i]);
        set_bit(dist_bs, d_end);

        if (verbose && depth < 6)
            printf("[TRAD-OPT] depth %d add %d (d_end=%d)\n", depth, next, d_end);

        if (dfs_endpoint_from_state(depth + 1, n, L, pos, dist_bs, verbose))
            return true;

        /* Rollback: undo all distances added in this step. */
        for (int i = 0; i < depth; ++i)
            clr_bit(dist_bs, new_dists[i]);
        clr_bit(dist_bs, d_end);
    }

    return false;
}

/* ---------------------------------------------------------------------------
 * solve_golomb_traditional_opt -- Public entry point.
 *
 * Sets up the fixed endpoints and launches the endpoint-aware DFS.
 * Returns true if a valid n-mark ruler of exactly `target_length` exists.
 * --------------------------------------------------------------------------- */
bool solve_golomb_traditional_opt(int n, int target_length, ruler_t *out, bool verbose)
{
    if (n > MAX_MARKS || target_length > MAX_LEN_BITSET)
        return false;
    if (n < 2) {
        if (n == 1) { out->marks = 1; out->length = 0; out->pos[0] = 0; return target_length == 0; }
        return false;
    }

    int pos[MAX_MARKS] = {0};

    if (n >= 4 && !verbose) {
        int ogr[MAX_MARKS];
        init_ogr_bounds_to(n, ogr);
        pos[0] = 0;
        pos[n - 1] = target_length;
        if (!dfs_bits(1, n, target_length, pos, ogr, choose_table(), true, NULL, NULL))
            return false;
        set_result(out, pos, n, target_length);
        return true;
    }

    uint64_t dist_bs[BS_WORDS] = {0};

    /* Fix both endpoints: pos[0] = 0, pos[n-1] = L. */
    pos[0] = 0;
    pos[n - 1] = target_length;

    /* The distance between the two endpoints (L itself) is immediately used. */
    set_bit(dist_bs, target_length);

    /* Search for n-2 inner marks between 1 and L-1. */
    if (!dfs_endpoint_from_state(1, n, target_length, pos, dist_bs, verbose))
        return false;

    out->marks = n;
    out->length = pos[n - 1];
    memcpy(out->pos, pos, n * sizeof(int));
    return true;
}

typedef struct { int s, t; } endpoint_cand_t;

/* All (second, third) prefixes allowed by the OGR and middle-mark bounds. */
static endpoint_cand_t *build_prefixes(int n, int L, const int *ogr, long long *total)
{
    endpoint_cand_t *cands = NULL;
    for (int pass = 0; pass < 2; ++pass) {
        long long k = 0;
        for (int s = 1; s < L; ++s) {
            if (s > mid_gap_limit(n, L, 1, 0, ogr) || L - s < ogr[n - 1]) break;
            for (int t = s + 1; t < L; ++t) {
                if (t - s > mid_gap_limit(n, L, 2, s, ogr) || L - t < ogr[n - 2]) break;
                if (cands) cands[k] = (endpoint_cand_t){s, t};
                ++k;
            }
        }
        *total = k;
        if (k == 0) return NULL;
        if (!cands && !(cands = (endpoint_cand_t *)malloc((size_t)k * sizeof(*cands)))) return NULL;
    }
    return cands;
}

long long count_golomb_traditional_opt(int n, int target_length)
{
    if (n < 5 || n > MAX_MARKS || target_length < 1 || target_length > MAX_LEN_BITSET)
        return -1;
    int ogr[MAX_MARKS];
    init_ogr_bounds_to(n, ogr);
    const uint8_t *ch = choose_table();
    long long total = 0, sum = 0;
    endpoint_cand_t *cands = build_prefixes(n, target_length, ogr, &total);
    if (!cands) return total ? -1 : 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:sum)
    for (long long i = 0; i < total; ++i) {
        int pos[MAX_MARKS] = {0, cands[i].s, cands[i].t};
        long long c = 0;
        dfs_bits(3, n, target_length, pos, ogr, ch, true, NULL, &c);
        sum += c;
    }
    free(cands);
    return sum;
}

/* The CPU reference for a CUDA frontier: L is fixed before any interior mark
 * is placed, then independent valid (s,t) prefixes are searched in parallel.
 * No LUT lookup occurs here; callers provide only a candidate length. */
bool solve_golomb_traditional_opt_mt(int n, int target_length,
                                     ruler_t *out, bool verbose)
{
    if (n > MAX_MARKS || target_length > MAX_LEN_BITSET)
        return false;
    if (n <= 3)
        return solve_golomb_traditional_opt(n, target_length, out, verbose);

#ifndef _OPENMP
    return solve_golomb_traditional_opt(n, target_length, out, verbose);
#else
    int ogr[MAX_MARKS];
    init_ogr_bounds_to(n, ogr);
    const uint8_t *ch = choose_table();
    long long total = 0;
    endpoint_cand_t *cands = build_prefixes(n, target_length, ogr, &total);
    if (!cands) {
        if (total > 0) { /* must not look like "no ruler exists" */
            fprintf(stderr, "out of memory (%lld prefixes)\n", total);
            exit(EXIT_FAILURE);
        }
        return false;
    }

    volatile int found = 0;
    ruler_t winner = {0};

#pragma omp parallel for schedule(dynamic, 1)
    for (long long i = 0; i < total; ++i) {
        int already_found;
#pragma omp atomic read
        already_found = found;
        if (already_found)
            continue;

        const int s = cands[i].s;
        const int t = cands[i].t;
        /* The three initial distances must already be different. */
        if (t - s == s)
            continue;

        int pos[MAX_MARKS] = {0};
        pos[0] = 0;
        pos[1] = s;
        pos[2] = t;
        pos[n - 1] = target_length;

        if (!verbose) {
            if (dfs_bits(3, n, target_length, pos, ogr, ch, true, &found, NULL)) {
                int old_found;
#pragma omp atomic capture
                { old_found = found; found = 1; }
                if (old_found == 0)
                    set_result(&winner, pos, n, target_length);
            }
            continue;
        }

        uint64_t dist_bs[BS_WORDS] = {0};
        const int initial[] = {target_length, s, t, t - s,
                               target_length - s, target_length - t};
        bool valid = true;
        for (size_t d = 0; d < sizeof(initial) / sizeof(initial[0]); ++d) {
            if (test_bit(dist_bs, initial[d])) {
                valid = false;
                break;
            }
            set_bit(dist_bs, initial[d]);
        }
        if (!valid)
            continue;

        if (dfs_endpoint_from_state(3, n, target_length, pos, dist_bs, verbose)) {
            int old_found;
#pragma omp atomic capture
            { old_found = found; found = 1; }
            if (old_found == 0) {
                winner.marks = n;
                winner.length = target_length;
                memcpy(winner.pos, pos, n * sizeof(int));
            }
        }
    }

    free(cands);
    if (!found)
        return false;
    *out = winner;
    return true;
#endif
}
