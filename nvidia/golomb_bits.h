/* Bit-parallel endpoint-aware DFS shared by the CUDA kernel and the host.
 *
 * State at level d (marks m_0=0 < ... < m_{d-1}=x placed, L fixed):
 *   D      absolute set of used distances (pairs and each mark to L)
 *   LIST   bit k  <=> x-k is a placed mark (k >= 1)
 *   MARKS  bit p  <=> p is a placed mark (L excluded)
 *   F      bit g  <=> candidate y = x+g is illegal, i.e.
 *            (i)   y - m_j in D for some j       (left distances)
 *            (ii)  L - y   in D                  (endpoint distance)
 *            (iii) y - m_j == L - y for some j   (the two new kinds clash)
 *
 * Placing y = x+g0 (e = L-y) turns F into
 *   F' = (F >> g0) | D' | E | midbit,   D' = D | LIST' | {e},
 *   E  = { m_j + L - 2y }  (e applied at every older mark, and the new left
 *                           distances seen from the endpoint side),
 *   midbit = (L-y)/2 when L-y is even (clash (iii) for the new mark).
 * All three predicates shift uniformly with x, so a single mask per level
 * suffices and the next legal candidate is one find-first-zero away.
 *
 * Bound (OGR(k) = optimal length of a k-mark ruler, proven values):
 *   mark index d at y:  L - y >= OGR(n-d), since [y, L] holds n-d marks.
 *   (The prefix side y >= OGR(d+1) holds automatically for a valid prefix.)
 * Choose table (see ../include/choose.h): the same bounds, sharpened by the
 * set of distances 1..16 that are already used.
 * Mirror symmetry (optional): the middle mark lies in the left half, see
 * gb_mid_gap().
 */
#ifndef GOLOMB_BITS_H
#define GOLOMB_BITS_H

#include <stdint.h>
#include "../include/choose.h"

#ifdef __CUDACC__
#define GB_HD __host__ __device__ __forceinline__
#else
#define GB_HD static inline
#endif

#if defined(__CUDA_ARCH__)
#define GB_UNROLL _Pragma("unroll")
#elif defined(__CUDACC__)
#define GB_UNROLL /* nvcc host pass: loops are small, gcc -O3 unrolls */
#else
#define GB_UNROLL _Pragma("GCC unroll 8")
#endif

#define GB_MAX_LEVELS 20 /* inner levels searched below a prefix */

GB_HD uint32_t gb_fsr(uint32_t lo, uint32_t hi, int r) /* low word of (hi:lo)>>r */
{
#ifdef __CUDA_ARCH__
    return __funnelshift_r(lo, hi, r);
#else
    return r ? (lo >> r) | (hi << (32 - r)) : lo;
#endif
}

GB_HD uint32_t gb_fsl(uint32_t lo, uint32_t hi, int r) /* high word of (hi:lo)<<r */
{
#ifdef __CUDA_ARCH__
    return __funnelshift_l(lo, hi, r);
#else
    return r ? (hi << r) | (lo >> (32 - r)) : hi;
#endif
}

GB_HD int gb_ctz(uint32_t v)
{
#ifdef __CUDA_ARCH__
    return __ffs((int)v) - 1;
#else
    return __builtin_ctz(v);
#endif
}

GB_HD int gb_clz(uint32_t v)
{
#ifdef __CUDA_ARCH__
    return __clz((int)v);
#else
    return __builtin_clz(v);
#endif
}

GB_HD int gb_popc(uint32_t v)
{
#ifdef __CUDA_ARCH__
    return __popc(v);
#else
    return __builtin_popcount(v);
#endif
}

template <int K>
GB_HD void gb_shr(uint32_t (&a)[K], int s)
{
    const int q = s >> 5, r = s & 31;
GB_UNROLL
    for (int step = 1; step < K; step <<= 1) {
        if (q & step) {
GB_UNROLL
            for (int i = 0; i < K; ++i) a[i] = (i + step < K) ? a[i + step] : 0u;
        }
    }
GB_UNROLL
    for (int i = 0; i < K; ++i) a[i] = gb_fsr(a[i], (i + 1 < K) ? a[i + 1] : 0u, r);
}

template <int K>
GB_HD void gb_shl(uint32_t (&a)[K], int s)
{
    const int q = s >> 5, r = s & 31;
GB_UNROLL
    for (int step = 1; step < K; step <<= 1) {
        if (q & step) {
GB_UNROLL
            for (int i = K - 1; i >= 0; --i) a[i] = (i - step >= 0) ? a[i - step] : 0u;
        }
    }
GB_UNROLL
    for (int i = K - 1; i >= 0; --i) a[i] = gb_fsl((i >= 1) ? a[i - 1] : 0u, a[i], r);
}

/* Extract word 0 (or words 0..1) of (a >> s) without copying or shifting all K words. */
template <int K>
GB_HD uint32_t gb_shr_w0(const uint32_t (&a)[K], int s)
{
    const int q = s >> 5;
    uint32_t lo = (q == 0) ? a[0] : 0u;
    uint32_t hi = (q == 0 && 1 < K) ? a[1] : 0u;
GB_UNROLL
    for (int i = 1; i < K; ++i) {
        if (q == i) {
            lo = a[i];
            hi = (i + 1 < K) ? a[i + 1] : 0u;
        }
    }
    return gb_fsr(lo, hi, s & 31);
}

template <int K>
GB_HD void gb_shr_w01(const uint32_t (&a)[K], int s, uint32_t &w0, uint32_t &w1)
{
    const int q = s >> 5, r = s & 31;
    uint32_t x0 = (q == 0) ? a[0] : 0u;
    uint32_t x1 = (q == 0 && 1 < K) ? a[1] : 0u;
    uint32_t x2 = (q == 0 && 2 < K) ? a[2] : 0u;
GB_UNROLL
    for (int i = 1; i < K; ++i) {
        if (q == i) {
            x0 = a[i];
            x1 = (i + 1 < K) ? a[i + 1] : 0u;
            x2 = (i + 2 < K) ? a[i + 2] : 0u;
        }
    }
    w0 = gb_fsr(x0, x1, r);
    w1 = gb_fsr(x1, x2, r);
}

/* Single-bit helpers.  Written as per-word arithmetic masks on purpose:
 * the obvious `if ((b >> 5) == i) a[i] |= m` loop is folded by nvcc into
 * a dynamically indexed a[b >> 5], which demotes the whole mask array to
 * local memory (hundreds of LDL/STL in the hot loop). */
GB_HD uint32_t gb_word_bit(int b, int i)
{
    const unsigned sh = (unsigned)(b - 32 * i);
    return sh < 32u ? (1u << sh) : 0u;
}

template <int K>
GB_HD void gb_set(uint32_t (&a)[K], int b)
{
GB_UNROLL
    for (int i = 0; i < K; ++i) a[i] |= gb_word_bit(b, i);
}

template <int K>
GB_HD void gb_clr(uint32_t (&a)[K], int b)
{
GB_UNROLL
    for (int i = 0; i < K; ++i) a[i] &= ~gb_word_bit(b, i);
}

template <int K>
GB_HD bool gb_test(const uint32_t (&a)[K], int b)
{
    uint32_t r = 0u;
GB_UNROLL
    for (int i = 0; i < K; ++i) r |= a[i] & gb_word_bit(b, i);
    return r != 0u;
}

/* Lowest clear bit of F within [lo, hi], or -1.
 * Selects the lowest non-zero word first so gb_ctz (BREV+FLO on GPU) runs
 * once per call instead of K times. */
template <int K>
GB_HD int gb_next_free(const uint32_t (&F)[K], int lo, int hi)
{
    uint32_t best_m = 0u;
    int best_b0 = 0;
GB_UNROLL
    for (int i = K - 1; i >= 0; --i) {
        const int b0 = 32 * i;
        uint32_t m = ~F[i];
        if (b0 + 31 < lo || b0 > hi) m = 0u;
        else {
            if (b0 < lo) m &= ~0u << (lo - b0);
            if (b0 + 31 > hi) m &= ~0u >> (31 - (hi - b0));
        }
        if (m) { best_m = m; best_b0 = b0; }
    }
    return best_m ? (best_b0 + gb_ctz(best_m)) : -1;
}

/* Highest clear bit of F within [1, hi], or -1. */
template <int K>
GB_HD int gb_prev_free(const uint32_t (&F)[K], int hi)
{
    if (hi < 1) return -1;
    uint32_t best_m = 0u;
    int best_b0 = 0;
GB_UNROLL
    for (int i = 0; i < K; ++i) {
        const int b0 = 32 * i;
        uint32_t m = ~F[i];
        if (i == 0) m &= ~1u;
        if (b0 > hi) m = 0u;
        else if (b0 + 31 > hi) m &= ~0u >> (31 - (hi - b0));
        if (m) { best_m = m; best_b0 = b0; }
    }
    return best_m ? (best_b0 + 31 - gb_clz(best_m)) : -1;
}

/* Fast leaf helpers for [1, hi] (no ctz needed unless a hit is found). */
template <int K>
GB_HD bool gb_has_free1(const uint32_t (&F)[K], int hi)
{
    uint32_t any = 0u;
GB_UNROLL
    for (int i = 0; i < K; ++i) {
        const int b0 = 32 * i;
        uint32_t m = ~F[i];
        if (i == 0) m &= ~1u;
        if (b0 > hi) m = 0u;
        else if (b0 + 31 > hi) m &= ~0u >> (31 - (hi - b0));
        any |= m;
    }
    return any != 0u;
}

template <int K>
GB_HD unsigned int gb_count_free1(const uint32_t (&F)[K], int hi)
{
    unsigned int cnt = 0u;
GB_UNROLL
    for (int i = 0; i < K; ++i) {
        const int b0 = 32 * i;
        uint32_t m = ~F[i];
        if (i == 0) m &= ~1u;
        if (b0 > hi) m = 0u;
        else if (b0 + 31 > hi) m &= ~0u >> (31 - (hi - b0));
        cnt += (unsigned int)gb_popc(m);
    }
    return cnt;
}

/* Sum of the k smallest distances >= 1 not in D, capped: returns a value
 * > cap as soon as the lower bound on the remaining distinct distances
 * exceeds cap. */
template <int K>
GB_HD int gb_sum_free(const uint32_t (&D)[K], int k, int cap)
{
    int sum = 0;
GB_UNROLL
    for (int i = 0; i < K; ++i) {
        if (i > 0 && sum + k * (32 * i) + ((k * (k - 1)) >> 1) > cap) return cap + 1;
        uint32_t m = ~D[i];
        if (i == 0) m &= ~1u;
        while (m) {
            const int d0 = 32 * i + gb_ctz(m);
            sum += d0;
            --k;
            if (sum + k * d0 + ((k * (k + 1)) >> 1) > cap) return cap + 1;
            if (k == 0) return sum;
            m &= m - 1u;
        }
    }
    return cap + 1;
}

/* Choose table: h_choose (host copy) and c_choose (__constant__ device
 * pointer) are defined by golomb_nv.cu before this header is included.  Both
 * always point to a full table (all zero when the data file is missing). */

/* Lower bound on the length of a segment holding m marks (m < n) that uses
 * no distance of D. */
template <int K>
GB_HD int gb_seg(const uint32_t (&D)[K], int n, int m, const int *ogr)
{
    const int o = ogr[m];
    if (m < 2 || m > CHOOSE_MAX_M || m >= n) return o;
    const uint32_t idx = ((uint32_t)m << CHOOSE_BITS) | ((D[0] >> 1) & ((1u << CHOOSE_BITS) - 1u));
#ifdef __CUDA_ARCH__
    const int v = c_choose[idx];
#else
    const int v = h_choose[idx];
#endif
    return v > o ? v : o;
}

/* Mirror symmetry via the middle mark: largest gap allowed for mark index d
 * placed after x.  No mark can sit at L/2 (that distance would occur twice),
 * so with h = (n-1)/2 exactly one of two mirror images has
 *   n odd:   pos[h] <= (L-1)/2
 *   n even:  pos[h] + pos[h+1] < L, hence also pos[h] <= (L-1)/2
 * Marks before h leave room for the marks up to h.  This cuts at the first
 * levels, unlike the former "first gap < last gap" rule. */
GB_HD int gb_mid_gap(int n, int L, int d, int x, const int *ogr)
{
    const int h = (n - 1) / 2;
    if (d <= h) return (L - 1) / 2 - ogr[h - d + 1] - x;
    if (!(n & 1) && d == h + 1) return L - 1 - 2 * x;
    return L;
}

template <int K>
GB_HD unsigned int gb_eval_leaf_parent(const uint32_t (&D)[K], const uint32_t (&LIST)[K],
                                       const uint32_t (&MARKS)[K], const uint32_t (&F)[K],
                                       int L, int y, int ng, int hi_leaf, bool count_mode, int &ng2_out)
{
    const int e = L - y;
    /* Only the two low words of the child mask matter for short last gaps. */
    if (hi_leaf <= 63) {
        const int h = hi_leaf;
        uint32_t Fl0, Fl1;
        gb_shr_w01(F, ng, Fl0, Fl1);
        Fl0 |= D[0];
        Fl1 |= D[1];
        const uint32_t L0 = LIST[0] | 1u, L1 = LIST[1];
        if (ng < 32) {
            Fl0 |= L0 << ng;
            Fl1 |= gb_fsl(L0, L1, ng);
        } else if (ng < 64) {
            Fl1 |= L0 << (ng - 32);
        }
        const int sh = L - 2 * y;
        if (sh >= 0) {
            if (sh < 32) {
                Fl0 |= MARKS[0] << sh;
                Fl1 |= gb_fsl(MARKS[0], MARKS[1], sh);
            } else if (sh < 64) {
                Fl1 |= MARKS[0] << (sh - 32);
            }
        } else {
            uint32_t s0, s1;
            gb_shr_w01(MARKS, -sh, s0, s1);
            Fl0 |= s0;
            Fl1 |= s1;
        }
        if ((e & 1) == 0) {
            const int eb = e >> 1;
            if (eb < 32) Fl0 |= 1u << eb;
            else if (eb < 64) Fl1 |= 1u << (eb - 32);
        }
        const uint32_t m0 = (~Fl0 & ~1u) & (h < 32 ? (~0u >> (31 - h)) : ~0u);
        const uint32_t m1 = (h >= 32) ? ((~Fl1) & (~0u >> (63 - h))) : 0u;
        if (!count_mode) {
            if (!(m0 | m1)) return 0u;
            ng2_out = m0 ? gb_ctz(m0) : (32 + gb_ctz(m1));
            return 1u;
        }
        return (unsigned int)(gb_popc(m0) + gb_popc(m1));
    }
    uint32_t Fl[K], Tl[K];
    GB_UNROLL for (int i = 0; i < K; ++i) { Fl[i] = F[i]; Tl[i] = LIST[i]; }
    Tl[0] |= 1u;
    gb_shl(Tl, ng);
    gb_shr(Fl, ng);
    GB_UNROLL for (int i = 0; i < K; ++i) { Fl[i] |= D[i] | Tl[i]; Tl[i] = MARKS[i]; }
    if (L - 2 * y >= 0) gb_shl(Tl, L - 2 * y);
    else gb_shr(Tl, 2 * y - L);
    GB_UNROLL for (int i = 0; i < K; ++i) Fl[i] |= Tl[i];
    if ((e & 1) == 0) gb_set(Fl, e >> 1);
    if (!count_mode) {
        if (!gb_has_free1(Fl, hi_leaf)) return 0u;
        ng2_out = gb_next_free(Fl, 1, hi_leaf);
        return 1u;
    }
    return gb_count_free1(Fl, hi_leaf);
}

template <int K>
GB_HD void gb_step(uint32_t (&D)[K], uint32_t (&LIST)[K], uint32_t (&MARKS)[K],
                   uint32_t (&F)[K], int L, int y, int ng)
{
    LIST[0] |= 1u;
    gb_shl(LIST, ng);
    const int e = L - y;
GB_UNROLL
    for (int i = 0; i < K; ++i) D[i] |= LIST[i];
    gb_set(D, e);
    uint32_t E[K];
GB_UNROLL
    for (int i = 0; i < K; ++i) E[i] = MARKS[i];
    if (L - 2 * y >= 0) gb_shl(E, L - 2 * y);
    else gb_shr(E, 2 * y - L);
    gb_set(MARKS, y);
    gb_shr(F, ng);
GB_UNROLL
    for (int i = 0; i < K; ++i) F[i] |= D[i] | E[i];
    if ((e & 1) == 0) gb_set(F, e >> 1);
}

template <int K>
GB_HD void gb_extract_marks(const uint32_t (&MARKS)[K], int *pos)
{
    int idx = 0;
    for (int i = 0; i < K; ++i) {
        uint32_t m = MARKS[i];
        while (m) {
            pos[idx++] = 32 * i + gb_ctz(m);
            m &= m - 1u;
        }
    }
}

/* Complete the prefix pos[0..depth-1] (pos[0]==0) to an n-mark Golomb ruler
 * of length L, with L+1 <= 32*K.  ogr[k] must hold OGR(k) for k < n.
 * Returns 1 and fills pos[0..n-1] on success, 0 if the subtree is exhausted,
 * -1 if *flag became nonzero.  With count != nullptr every solution is
 * counted and the search continues (returns 0).  Mirror pruning keeps one of
 * each pair of mirror images (middle mark in the left half). */
template <int K>
GB_HD int gb_dfs(int n, int L, int depth, int *pos, const int *ogr, bool mirror,
                 volatile int *flag, long long *count)
{
    if (depth < 1 || depth > n - 1 || L + 1 > 32 * K || n - 1 - depth > GB_MAX_LEVELS) return 0;
    if (pos[0] != 0) return 0;

    uint32_t D[K], LIST[K], MARKS[K], F[K];
GB_UNROLL
    for (int i = 0; i < K; ++i) { D[i] = 0u; LIST[i] = 0u; MARKS[i] = 0u; F[i] = 0u; }
    gb_set(D, L);
    MARKS[0] = 1u;
    if ((L & 1) == 0) gb_set(F, L >> 1);

    int x = 0;
    for (int a = 1; a < depth; ++a) {
        const int y = pos[a];
        const int ng = y - x;
        if (ng <= 0 || y >= L || gb_test(F, ng)) return 0;
        if (mirror && ng > gb_mid_gap(n, L, a, x, ogr)) return 0;
        gb_step(D, LIST, MARKS, F, L, y, ng);
        x = y;
    }

    if (depth == n - 1) {
        pos[n - 1] = L;
        if (count) { ++*count; return 0; }
        return 1;
    }

    if (depth == n - 2) {
        int hi_leaf = L - ogr[2] - x;
        if (mirror) {
            const int q = gb_mid_gap(n, L, depth, x, ogr);
            if (q < hi_leaf) hi_leaf = q;
        }
        if (hi_leaf < 1) return 0;
        if (!count) {
            if (!gb_has_free1(F, hi_leaf)) return 0;
            pos[n - 2] = x + gb_next_free(F, 1, hi_leaf);
            pos[n - 1] = L;
            return 1;
        }
        *count += gb_count_free1(F, hi_leaf);
        return 0;
    }

#ifndef GB_NO_FREE_BOUND
    const bool use_free = true;
#else
    const bool use_free = false;
#endif
    uint32_t Fst[GB_MAX_LEVELS][K];
    int hi_st[GB_MAX_LEVELS];
    int d = depth;
    int g = 0;
    int hi = 0;
    unsigned int steps = 0;
    for (;;) {
        if (flag && ((++steps & 1023u) == 0u) && *flag) return -1;
        const int lo = g + 1;
        int ng;
        int gz = 0;
        if (g == 0) {
            hi = L - gb_seg(D, n, n - d, ogr) - x;
            gz = gb_prev_free(F, L - 1 - x); /* largest legal last inner mark */
            const int hi_m = gz - gb_seg(D, n, n - 1 - d, ogr);
            if (hi_m < hi) hi = hi_m;
            if (mirror) {
                const int q = gb_mid_gap(n, L, d, x, ogr);
                if (q < hi) hi = q;
            }
            /* [x, L] itself; its span L-x is in D, so skip it if in the mask */
            if (L - x > CHOOSE_BITS && L - x < gb_seg(D, n, n - d + 1, ogr)) hi = 0;
            ng = (lo <= hi) ? gb_next_free(F, lo, hi) : -1;
            if (use_free && ng >= 0) {
                const int sf = gb_sum_free(D, n - 1 - d, L - x - ng);
                if (sf > L - x - ng) ng = -1;
                else if (L - sf - x < hi) hi = L - sf - x;
            }
        } else {
            ng = (lo <= hi) ? gb_next_free(F, lo, hi) : -1;
        }
        if (ng >= 0 && d == n - 3) {
            do {
                const int y = x + ng;
                const int hi_leaf = gz - ng;
                int ng2 = 0;
                const unsigned int c_add = gb_eval_leaf_parent(D, LIST, MARKS, F, L, y, ng, hi_leaf, count != nullptr, ng2);
                if (!count) {
                    if (c_add) {
                        pos[n - 3] = y;
                        pos[n - 2] = y + ng2;
                        pos[n - 1] = L;
                        return 1;
                    }
                } else {
                    *count += c_add;
                }
                ng = (ng + 1 <= hi) ? gb_next_free(F, ng + 1, hi) : -1;
            } while (ng >= 0);
        }
        if (ng >= 0) {
            const int y = x + ng;
GB_UNROLL
            for (int i = 0; i < K; ++i) Fst[d - depth][i] = F[i];
            hi_st[d - depth] = hi;
            pos[d] = y;
            gb_step(D, LIST, MARKS, F, L, y, ng);
            x = y;
            ++d;
            g = 0;
        } else {
            if (d == depth) return 0;
            --d;
            const int y = x;
            const int gg = y - pos[d - 1];
GB_UNROLL
            for (int i = 0; i < K; ++i) { F[i] = Fst[d - depth][i]; D[i] &= ~LIST[i]; }
            hi = hi_st[d - depth];
            gb_clr(D, L - y);
            gb_clr(MARKS, y);
            gb_shr(LIST, gg);
            LIST[0] &= ~1u;
            x = y - gg;
            g = gg;
        }
    }
}

GB_HD void gb_count_add(unsigned long long *c, unsigned int delta = 1u)
{
#ifdef __CUDA_ARCH__
    atomicAdd(c, (unsigned long long)delta);
#else
    *c += delta;
#endif
}

/* Register-stack variant for the GPU.  The per-level masks live in a
 * statically indexed shift register (LV levels deep) instead of a
 * dynamically indexed local array: with ~1000 threads per SM the local
 * stack no longer fits L1 and every push/pop became a DRAM round trip.
 * With the d == n-3 leaf-parent check inlined, only levels depth..n-4
 * push onto the stack, so n-3-depth <= LV suffices. */
template <int K, int LV>
GB_HD int gb_dfs_reg(int n, int L, int s, int t, int u, int v, int w,
                     const int *ogr, bool mirror, volatile int *flag,
                     int *result, int *winner, unsigned long long *count = nullptr)
{
    const int depth = 4 + (v > 0) + (w > 0);
    if (depth > n - 1 || L + 1 > 32 * K || n - 3 - depth > LV) return 0;

    uint32_t D[K], LIST[K], MARKS[K], F[K];
    GB_UNROLL
    for (int i = 0; i < K; ++i) { D[i] = 0u; LIST[i] = 0u; MARKS[i] = 0u; F[i] = 0u; }
    gb_set(D, L);
    MARKS[0] = 1u;
    if ((L & 1) == 0) gb_set(F, L >> 1);

    int x = 0;
    const int m_init[5] = {s, t, u, v, w};
    GB_UNROLL
    for (int a = 0; a < 5; ++a) {
        if (a + 1 < depth) {
            const int y = m_init[a];
            const int ng = y - x;
            if (ng <= 0 || y >= L || gb_test(F, ng)) return 0;
            if (mirror && ng > gb_mid_gap(n, L, a + 1, x, ogr)) return 0;
            gb_step(D, LIST, MARKS, F, L, y, ng);
            x = y;
        }
    }

    if (depth == n - 1) {
        if (count) { gb_count_add(count, 1u); return 0; }
        if (result && winner) {
#ifdef __CUDA_ARCH__
            if (atomicCAS(winner, 0, 1) == 0) {
                gb_extract_marks(MARKS, result);
                result[n - 1] = L;
                __threadfence_system();
            }
#endif
        }
        return 1;
    }

    if (depth == n - 2) {
        int hi_leaf = L - ogr[2] - x;
        if (mirror) {
            const int q = gb_mid_gap(n, L, depth, x, ogr);
            if (q < hi_leaf) hi_leaf = q;
        }
        if (hi_leaf < 1) return 0;
        if (!count) {
            if (!gb_has_free1(F, hi_leaf)) return 0;
            const int ng2 = gb_next_free(F, 1, hi_leaf);
            if (result && winner) {
#ifdef __CUDA_ARCH__
                if (atomicCAS(winner, 0, 1) == 0) {
                    gb_extract_marks(MARKS, result);
                    result[n - 2] = x + ng2;
                    result[n - 1] = L;
                    __threadfence_system();
                }
#endif
            }
            return 1;
        }
        const unsigned int c_add = gb_count_free1(F, hi_leaf);
        if (c_add) gb_count_add(count, c_add);
        return 0;
    }

    uint32_t st[LV > 0 ? LV : 1][K];
    /* For K <= 8 (L <= 255) and LV <= 12, pack 16-bit (hi << 8 | ng) into uint64_t registers. */
    uint64_t gs0 = 0ULL, gs1 = 0ULL, gs2 = 0ULL;
    uint32_t gs_arr[(K <= 8 && LV <= 12) ? 1 : (LV > 0 ? LV : 1)];
    GB_UNROLL
    for (int k = 0; k < (LV > 0 ? LV : 1); ++k) {
        if (!(K <= 8 && LV <= 12)) gs_arr[k] = 0u;
        GB_UNROLL for (int i = 0; i < K; ++i) st[k][i] = 0u;
    }
    int d = depth;
    int g = 0;
    int hi = 0;
    unsigned int steps = 0;
    for (;;) {
        if (flag && ((++steps & 1023u) == 0u) && *flag) return -1;
        const int lo = g + 1;
        int ng;
        int gz = 0;
        if (g == 0) {
            hi = L - gb_seg(D, n, n - d, ogr) - x;
            gz = gb_prev_free(F, L - 1 - x); /* largest legal last inner mark */
            const int hi_m = gz - gb_seg(D, n, n - 1 - d, ogr);
            if (hi_m < hi) hi = hi_m;
            if (mirror) {
                const int q = gb_mid_gap(n, L, d, x, ogr);
                if (q < hi) hi = q;
            }
            /* [x, L] itself; its span L-x is in D, so skip it if in the mask */
            if (L - x > CHOOSE_BITS && L - x < gb_seg(D, n, n - d + 1, ogr)) hi = 0;
            ng = (lo <= hi) ? gb_next_free(F, lo, hi) : -1;
#ifndef GB_REG_NO_FREE_BOUND
            if (ng >= 0) {
                const int sf = gb_sum_free(D, n - 1 - d, L - x - ng);
                if (sf > L - x - ng) ng = -1;
                else if (L - sf - x < hi) hi = L - sf - x;
            }
#endif
        } else {
            ng = (lo <= hi) ? gb_next_free(F, lo, hi) : -1;
        }
        if (ng >= 0 && d == n - 3) {
            do {
                const int y = x + ng;
                const int hi_leaf = gz - ng;
                int ng2 = 0;
                const unsigned int c_add = gb_eval_leaf_parent(D, LIST, MARKS, F, L, y, ng, hi_leaf, count != nullptr, ng2);
                if (!count) {
                    if (c_add) {
                        if (result && winner) {
#ifdef __CUDA_ARCH__
                            if (atomicCAS(winner, 0, 1) == 0) {
                                gb_extract_marks(MARKS, result);
                                result[n - 3] = y;
                                result[n - 2] = y + ng2;
                                result[n - 1] = L;
                                __threadfence_system();
                            }
#endif
                        }
                        return 1;
                    }
                } else {
                    if (c_add) gb_count_add(count, c_add);
                }
                ng = (ng + 1 <= hi) ? gb_next_free(F, ng + 1, hi) : -1;
            } while (ng >= 0);
        }
        if (ng >= 0) {
            const int y = x + ng;
            GB_UNROLL
            for (int k = LV - 1; k > 0; --k) {
                if (!(K <= 8 && LV <= 12)) gs_arr[k] = gs_arr[k - 1];
                GB_UNROLL for (int i = 0; i < K; ++i) st[k][i] = st[k - 1][i];
            }
            if (K <= 8 && LV <= 12) {
                const uint32_t pk = ((uint32_t)hi << 8) | (uint32_t)ng;
                if (LV > 8) gs2 = (gs2 << 16) | (gs1 >> 48);
                if (LV > 4) gs1 = (gs1 << 16) | (gs0 >> 48);
                gs0 = (gs0 << 16) | (uint64_t)pk;
            } else {
                gs_arr[0] = ((uint32_t)hi << 16) | (uint32_t)ng;
            }
            GB_UNROLL for (int i = 0; i < K; ++i) st[0][i] = F[i];
            gb_step(D, LIST, MARKS, F, L, y, ng);
            x = y;
            ++d;
            g = 0;
        } else {
            if (d == depth) return 0;
            --d;
            const int y = x;
            int gg;
            if (K <= 8 && LV <= 12) {
                const uint32_t pk = (uint32_t)(gs0 & 0xFFFFu);
                gg = (int)(pk & 0xFFu);
                hi = (int)(pk >> 8);
                if (LV > 8) {
                    gs0 = (gs0 >> 16) | (gs1 << 48);
                    gs1 = (gs1 >> 16) | (gs2 << 48);
                    gs2 >>= 16;
                } else if (LV > 4) {
                    gs0 = (gs0 >> 16) | (gs1 << 48);
                    gs1 >>= 16;
                } else {
                    gs0 >>= 16;
                }
            } else {
                const uint32_t pk = gs_arr[0];
                gg = (int)(pk & 0xFFFFu);
                hi = (int)(pk >> 16);
            }
            GB_UNROLL
            for (int i = 0; i < K; ++i) { F[i] = st[0][i]; D[i] &= ~LIST[i]; }
            GB_UNROLL
            for (int k = 0; k < LV - 1; ++k) {
                if (!(K <= 8 && LV <= 12)) gs_arr[k] = gs_arr[k + 1];
                GB_UNROLL for (int i = 0; i < K; ++i) st[k][i] = st[k + 1][i];
            }
            gb_clr(D, L - y);
            gb_clr(MARKS, y);
            gb_shr(LIST, gg);
            LIST[0] &= ~1u;
            x = y - gg;
            g = gg;
        }
    }
}

#endif /* GOLOMB_BITS_H */
