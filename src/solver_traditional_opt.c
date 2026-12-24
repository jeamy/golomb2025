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

#if defined(__SIZEOF_INT128__)
typedef unsigned __int128 u128_to;

static inline int u128_ctz_to(u128_to m)
{
    uint64_t lo = (uint64_t)m;
    return lo ? __builtin_ctzll(lo) : (64 + __builtin_ctzll((uint64_t)(m >> 64)));
}

static inline int u128_msb_to(u128_to m)
{
    uint64_t hi = (uint64_t)(m >> 64);
    return hi ? (127 - __builtin_clzll(hi)) : (63 - __builtin_clzll((uint64_t)m));
}

static inline int u128_next_free_to(u128_to F, int lo, int hi)
{
    if (lo > hi) return -1;
    u128_to mask = (~(u128_to)0 << lo) & (~(u128_to)0 >> (127 - hi));
    u128_to m = (~F) & mask;
    return m ? u128_ctz_to(m) : -1;
}

static inline int u128_prev_free_to(u128_to F, int hi)
{
    if (hi < 1) return -1;
    u128_to mask = (~(u128_to)1) & (~(u128_to)0 >> (127 - hi));
    u128_to m = (~F) & mask;
    return m ? u128_msb_to(m) : -1;
}

static inline int u128_sum_free_to(u128_to D, int k, int cap)
{
    if (k <= 0) return 0;
    int sum = 0;
    uint64_t m0 = ~(uint64_t)D & ~1ULL;
    while (m0) {
        int d0 = __builtin_ctzll(m0);
        sum += d0;
        --k;
        if (sum + k * d0 + ((k * (k + 1)) >> 1) > cap) return cap + 1;
        if (k == 0) return sum;
        m0 &= m0 - 1ULL;
    }
    if (sum + k * 64 + ((k * (k - 1)) >> 1) > cap) return cap + 1;
    uint64_t m1 = ~(uint64_t)(D >> 64);
    while (m1) {
        int d0 = 64 + __builtin_ctzll(m1);
        sum += d0;
        --k;
        if (sum + k * d0 + ((k * (k + 1)) >> 1) > cap) return cap + 1;
        if (k == 0) return sum;
        m1 &= m1 - 1ULL;
    }
    return cap + 1;
}

static inline void u128_step_to(u128_to *D, u128_to *LIST, u128_to *MARKS, u128_to *F,
                                int L, int y, int ng)
{
    const u128_to one = 1;
    const int e = L - y;
    const int sh = L - 2 * y;
    *LIST = (*LIST | one) << ng;
    *D |= *LIST | (one << e);
    u128_to E = (sh >= 0) ? (*MARKS << sh) : (*MARKS >> (-sh));
    *MARKS |= one << y;
    *F = (*F >> ng) | *D | E | ((e & 1) == 0 ? (one << (e >> 1)) : 0);
}

/* Native 128-bit bit-parallel endpoint-aware DFS for L <= 127. */
static bool dfs_bits128_to(int depth, int n, int L, int *pos, const int *ogr,
                           bool mirror, volatile int *found_flag)
{
    if (depth < 1 || depth > n - 1 || L > 127) return false;
    const u128_to one = 1;
    u128_to D = one << L;
    u128_to LIST = 0;
    u128_to MARKS = one;
    u128_to F = ((L & 1) == 0) ? (one << (L >> 1)) : 0;

    int x = 0;
    for (int a = 1; a < depth; ++a) {
        const int y = pos[a];
        const int ng = y - x;
        if (ng <= 0 || y >= L || ((F >> ng) & 1)) return false;
        u128_step_to(&D, &LIST, &MARKS, &F, L, y, ng);
        x = y;
    }

    if (depth == n - 1) {
        if (mirror && n >= 3 && !(pos[1] < L - pos[n - 2])) return false;
        pos[n - 1] = L;
        return true;
    }

    if (depth == n - 2) {
        int hi_z = L - (mirror ? pos[1] + 1 : 1) - x;
        int ng2 = u128_next_free_to(F, 1, hi_z);
        if (ng2 < 0) return false;
        pos[n - 2] = x + ng2;
        pos[n - 1] = L;
        return true;
    }

    u128_to Fst[MAX_MARKS];
    int hi_st[MAX_MARKS];
    int gz_st[MAX_MARKS];
    int d = depth;
    int g = 0;
    int hi = 0;
    int gz = 0;
    unsigned int steps = 0;

    for (;;) {
        if (found_flag && ((++steps & 1023u) == 0u) && *found_flag) return false;
        const int lo = g + 1;
        int ng;
        if (g == 0) {
            hi = L - ogr[n - d] - x;
            if (d == 1) {
                int sym = (L - 1 - ogr[n - 2]) / 2;
                if (sym < hi) hi = sym;
            } else {
                int hi_z = L - (mirror ? pos[1] + 1 : 1) - x;
                gz = u128_prev_free_to(F, hi_z);
                int hi_m = gz - ogr[n - 1 - d];
                if (hi_m < hi) hi = hi_m;
            }
            ng = (lo <= hi) ? u128_next_free_to(F, lo, hi) : -1;
            if (ng >= 0) {
                int sf = u128_sum_free_to(D, n - 1 - d, L - x - ng);
                if (sf > L - x - ng) ng = -1;
                else if (L - sf - x < hi) hi = L - sf - x;
            }
        } else {
            ng = (lo <= hi) ? u128_next_free_to(F, lo, hi) : -1;
        }

        if (ng >= 0 && d == n - 3) {
            do {
                const int y = x + ng;
                const int e = L - y;
                const int hi_leaf = gz - ng;
                const int sh = L - 2 * y;
                if (hi_leaf <= 63) {
                    uint64_t Fl0 = (uint64_t)(F >> ng) | (uint64_t)D;
                    if (ng < 64) Fl0 |= ((uint64_t)LIST | 1ULL) << ng;
                    if (sh >= 0) {
                        if (sh < 64) Fl0 |= (uint64_t)MARKS << sh;
                    } else {
                        Fl0 |= (uint64_t)(MARKS >> (-sh));
                    }
                    if ((e & 1) == 0 && (e >> 1) < 64) Fl0 |= 1ULL << (e >> 1);
                    uint64_t m_leaf = (~Fl0 & ~1ULL) & (~0ULL >> (63 - hi_leaf));
                    if (m_leaf) {
                        pos[n - 3] = y;
                        pos[n - 2] = y + __builtin_ctzll(m_leaf);
                        pos[n - 1] = L;
                        return true;
                    }
                } else {
                    u128_to L_sh = (LIST | one) << ng;
                    u128_to E = (sh >= 0) ? (MARKS << sh) : (MARKS >> (-sh));
                    u128_to Fl = (F >> ng) | D | L_sh | E | ((e & 1) == 0 ? (one << (e >> 1)) : 0);
                    int ng2 = u128_next_free_to(Fl, 1, hi_leaf);
                    if (ng2 >= 0) {
                        pos[n - 3] = y;
                        pos[n - 2] = y + ng2;
                        pos[n - 1] = L;
                        return true;
                    }
                }
                ng = (ng + 1 <= hi) ? u128_next_free_to(F, ng + 1, hi) : -1;
            } while (ng >= 0);
        }

        if (ng >= 0) {
            const int y = x + ng;
            Fst[d] = F;
            hi_st[d] = hi;
            gz_st[d] = gz;
            pos[d] = y;
            u128_step_to(&D, &LIST, &MARKS, &F, L, y, ng);
            x = y;
            ++d;
            g = 0;
        } else {
            if (d == depth) return false;
            --d;
            const int y = x;
            const int gg = y - pos[d - 1];
            F = Fst[d];
            hi = hi_st[d];
            gz = gz_st[d];
            D &= ~LIST;
            D &= ~(one << (L - y));
            MARKS &= ~(one << y);
            LIST = (LIST >> gg) & ~one;
            x = y - gg;
            g = gg;
        }
    }
}
#endif /* __SIZEOF_INT128__ */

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

#if defined(__SIZEOF_INT128__)
    if (target_length <= 127 && n >= 4 && !verbose) {
        int ogr[MAX_MARKS];
        init_ogr_bounds_to(n, ogr);
        pos[0] = 0;
        pos[n - 1] = target_length;
        if (!dfs_bits128_to(1, n, target_length, pos, ogr, true, NULL))
            return false;
        out->marks = n;
        out->length = pos[n - 1];
        memcpy(out->pos, pos, n * sizeof(int));
        return true;
    }
#endif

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
    typedef struct { int s, t; } endpoint_cand_t;

    int ogr[MAX_MARKS];
    init_ogr_bounds_to(n, ogr);

    const int T = target_length - ogr[n - 2];
    int second_max = (target_length - 1 - ogr[n - 2]) / 2;
    if (second_max > T - 1) second_max = T - 1;
    if (second_max < 1)
        return false;

    long long total = 0;
    for (int s = 1; s <= second_max; ++s) {
        int need_t = ogr[n - 2];
        int nm = ogr[n - 3] + s + 1;
        if (need_t < nm) need_t = nm;
        int max_t = target_length - need_t;
        const int cnt = max_t - s;
        if (cnt > 0) total += cnt;
    }
    if (total <= 0)
        return false;

    endpoint_cand_t *cands = (endpoint_cand_t *)malloc((size_t)total * sizeof(*cands));
    if (!cands)
        return false;

    long long k = 0;
    for (int s = 1; s <= second_max; ++s) {
        int need_t = ogr[n - 2];
        int nm = ogr[n - 3] + s + 1;
        if (need_t < nm) need_t = nm;
        int max_t = target_length - need_t;
        for (int t = s + 1; t <= max_t; ++t)
            cands[k++] = (endpoint_cand_t){s, t};
    }

    volatile int found = 0;
    ruler_t winner = {0};

#pragma omp parallel for schedule(dynamic, 4)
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

#if defined(__SIZEOF_INT128__)
        if (target_length <= 127 && !verbose) {
            if (dfs_bits128_to(3, n, target_length, pos, ogr, true, &found)) {
                int old_found;
#pragma omp atomic capture
                { old_found = found; found = 1; }
                if (old_found == 0) {
                    winner.marks = n;
                    winner.length = target_length;
                    memcpy(winner.pos, pos, n * sizeof(int));
                }
            }
            continue;
        }
#endif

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
