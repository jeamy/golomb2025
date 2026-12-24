/* Narrow-mask DFS kernel, included by golomb_nv.cu after golomb_bits.h.
 *
 * Same search tree as gb_dfs_reg (see golomb_bits.h for the state and the
 * pruning rules), but laid out for the GPU:
 *
 *  - Narrow masks.  With the last mark at x only gaps up to R = L-x can still
 *    occur between future marks, so D and F (and the F stack) need R+1 bits
 *    instead of L+1.  K = words for the largest R of the chunk.  Old marks
 *    stay covered: z - m_j = y - m_i is the same as z - y = m_j - m_i.
 *  - No MARKS mask.  E, the marks seen from the right end, is LIST reversed:
 *    bit g of E <=> bit (e-g) of LIST after the step, with e = L-y.
 *  - LIST keeps the full width KL (words of L): backtracking shifts it right
 *    again, and marks shifted out of a narrow mask would be lost.
 *  - One flat loop.  Fetching a prefix, testing a leaf parent, pushing and
 *    popping are all single iterations, so the 32 threads of a warp do not
 *    wait for the longest subtree or the longest leaf loop among them.
 *  - gap and hi of each level are packed into 16 bits: needs R <= 255.
 */
#ifndef GOLOMB_NARROW_H
#define GOLOMB_NARROW_H

template <int K, int KL>
__device__ __forceinline__ void nr_step(uint32_t (&D)[K], uint32_t (&LIST)[KL], uint32_t (&F)[K], int e, int ng)
{
    LIST[0] |= 1u;
    gb_shl(LIST, ng);
    uint32_t E[K];
    GB_UNROLL for (int i = 0; i < K; ++i) {
        D[i] |= LIST[i];
        E[i] = __brev(LIST[K - 1 - i]);
    }
    gb_set(D, e);
    gb_shr(E, 32 * K - 1 - e);
    gb_shr(F, ng);
    GB_UNROLL for (int i = 0; i < K; ++i) F[i] |= D[i] | E[i];
    if (!(e & 1)) gb_set(F, e >> 1);
}

/* Leaf parent: the next-to-last inner mark goes to x+ng, the last one at most
 * h further.  Number of legal last marks (count) or 0/1 with its gap in ng2. */
template <int K, int KL>
__device__ __forceinline__ unsigned nr_leaf(const uint32_t (&D)[K], const uint32_t (&LIST)[KL],
                                            const uint32_t (&F)[K], int R, int ng, int h,
                                            bool count, int &ng2)
{
    const int e = R - ng;
    if (h <= 63) { /* only the two low words of the child's F matter */
        uint32_t f0, f1;
        gb_shr_w01(F, ng, f0, f1);
        f0 |= D[0];
        f1 |= D[1];
        const uint32_t l0 = LIST[0] | 1u, l1 = LIST[1];
        if (ng < 32) {
            f0 |= l0 << ng;
            f1 |= gb_fsl(l0, l1, ng);
        } else if (ng < 64) {
            f1 |= l0 << (ng - 32);
        }
        /* bit j of E = bit (t-j) of LIST|1: reverse the window [t-63, t] */
        const int t = e - ng;
        if (t >= 0) {
            uint32_t w0, w1;
            if (t >= 63) {
                gb_shr_w01(LIST, t - 63, w0, w1);
                if (t == 63) w0 |= 1u;
            } else {
                const int sh = 63 - t;
                if (sh < 32) {
                    w0 = l0 << sh;
                    w1 = gb_fsl(l0, l1, sh);
                } else {
                    w0 = 0u;
                    w1 = l0 << (sh - 32);
                }
            }
            f0 |= __brev(w1);
            f1 |= __brev(w0);
        }
        if (!(e & 1)) {
            const int b = e >> 1;
            if (b < 32) f0 |= 1u << b;
            else if (b < 64) f1 |= 1u << (b - 32);
        }
        const uint32_t m0 = ~f0 & ~1u & (h < 32 ? ~0u >> (31 - h) : ~0u);
        const uint32_t m1 = h >= 32 ? ~f1 & (~0u >> (63 - h)) : 0u;
        if (count) return (unsigned)(gb_popc(m0) + gb_popc(m1));
        if (!(m0 | m1)) return 0u;
        ng2 = m0 ? gb_ctz(m0) : 32 + gb_ctz(m1);
        return 1u;
    }
    uint32_t D2[K], L2[KL], F2[K];
    GB_UNROLL for (int i = 0; i < K; ++i) { D2[i] = D[i]; F2[i] = F[i]; }
    GB_UNROLL for (int i = 0; i < KL; ++i) L2[i] = LIST[i];
    nr_step(D2, L2, F2, e, ng);
    if (count) return gb_count_free1(F2, h);
    if (!gb_has_free1(F2, h)) return 0u;
    ng2 = gb_next_free(F2, 1, h);
    return 1u;
}

/* State of a valid prefix with `depth` marks (including 0). */
template <int K, int KL>
__device__ __forceinline__ void nr_load(const FrontierPrefix *p, int depth, int L, int &x,
                                        uint32_t (&D)[K], uint32_t (&LIST)[KL], uint32_t (&F)[K])
{
    const int *m = &p->s; /* s, t, u, v, w are marks 1..5 */
    x = m[depth - 2];
    GB_UNROLL for (int i = 0; i < K; ++i) D[i] = F[i] = 0u;
    GB_UNROLL for (int i = 0; i < KL; ++i) LIST[i] = 0u;
#pragma unroll 1
    for (int a = 0; a < depth; ++a) {
        const int ma = a ? m[a - 1] : 0;
        if (a < depth - 1) gb_set(LIST, x - ma);
        /* y - ma == L - y */
        if (!((L + ma) & 1) && (L + ma) / 2 > x) gb_set(F, (L + ma) / 2 - x);
#pragma unroll 1
        for (int b = a + 1; b <= depth; ++b) {
            const int dist = (b == depth ? L : m[b - 1]) - ma;
            gb_set(D, dist);
            if (L - dist > x) gb_set(F, L - dist - x);
#pragma unroll 1
            for (int c = 0; c < depth; ++c) {
                const int y = dist + (c ? m[c - 1] : 0);
                if (y > x) gb_set(F, y - x);
            }
        }
    }
}

/* Persistent kernel: each thread pulls prefixes from *next until the chunk is
 * drained.  Every prefix needs depth <= n-3, L-x < 32*K and L-x <= 255;
 * LV >= n-3-depth levels are stacked in registers.  See dfs_bits_kernel for
 * the stop protocol. */
template <int KL, int K, int LV>
__global__ void __launch_bounds__(256)
narrow_dfs_kernel(int n, int L, const FrontierPrefix *__restrict__ list, long long count,
                  unsigned long long *__restrict__ next, int mirror,
                  volatile int *__restrict__ stop, volatile int *__restrict__ found_flag,
                  int *__restrict__ result, int *__restrict__ winner,
                  unsigned long long *__restrict__ nsol)
{
    static_assert(K >= 2 && K <= 8 && KL >= K && LV <= 12, "packing limits");
    uint32_t D[K], LIST[KL], F[K], st[LV][K];
    uint64_t gs0 = 0ULL, gs1 = 0ULL, gs2 = 0ULL; /* (hi << 8 | gap) per level */
    GB_UNROLL for (int i = 0; i < K; ++i) D[i] = F[i] = 0u;
    GB_UNROLL for (int i = 0; i < KL; ++i) LIST[i] = 0u;
    GB_UNROLL for (int k = 0; k < LV; ++k) GB_UNROLL for (int i = 0; i < K; ++i) st[k][i] = 0u;
    const int *ogr = c_ogr;
    unsigned item = 0, steps = 0;
    int x = 0, d = -1, depth = 0; /* d < 0: needs a new prefix */
    int g = 0;                    /* last gap tried at level d, 0 = level is new */
    int hi = 0, gz = 0;

    for (;;) {
        if (d < 0) {
            if (*stop) return;
            const unsigned long long i = atomicAdd(next, 1ULL);
            if (i >= (unsigned long long)count) return;
            item = (unsigned)i;
            depth = prefix_depth(list[item]);
            nr_load(list + item, depth, L, x, D, LIST, F);
            d = depth;
            g = 0;
        }
        if ((++steps & 1023u) == 0u && *stop) return;

        const int R = L - x;
        if (g == 0) {
            /* The free-distance sum of gb_dfs_reg is omitted: next to the
             * choose table it costs more than it prunes. */
            hi = R - gb_seg(D, n, n - d, ogr);
            gz = gb_prev_free(F, R - 1); /* largest legal last inner mark */
            const int hi_m = gz - gb_seg(D, n, n - 1 - d, ogr);
            if (hi_m < hi) hi = hi_m;
            if (mirror) {
                const int q = gb_mid_gap(n, L, d, x, ogr);
                if (q < hi) hi = q;
            }
        }
        const int ng = g < hi ? gb_next_free(F, g + 1, hi) : -1;

        if (ng >= 0 && d == n - 3) {
            int ng2 = 0;
            const unsigned c = nr_leaf(D, LIST, F, R, ng, gz - ng, nsol != nullptr, ng2);
            if (c && nsol) gb_count_add(nsol, c);
            if (c && !nsol) {
                if (atomicCAS(winner, 0, 1) == 0) {
                    const int *m = &list[item].s;
                    result[0] = 0;
                    for (int a = 1; a < depth; ++a) result[a] = m[a - 1];
                    int y = x;
                    for (int a = n - 4; a >= depth; --a) {
                        result[a] = y;
                        y -= (int)(gs0 & 0xFFu);
                        gs0 = (gs0 >> 16) | (gs1 << 48);
                        gs1 = (gs1 >> 16) | (gs2 << 48);
                        gs2 >>= 16;
                    }
                    result[n - 3] = x + ng;
                    result[n - 2] = x + ng + ng2;
                    result[n - 1] = L;
                    __threadfence_system();
                }
                *stop = 1;
                *found_flag = 1;
                return;
            }
            g = ng;
        } else if (ng >= 0) {
            GB_UNROLL for (int k = LV - 1; k > 0; --k) GB_UNROLL for (int i = 0; i < K; ++i) st[k][i] = st[k - 1][i];
            GB_UNROLL for (int i = 0; i < K; ++i) st[0][i] = F[i];
            if (LV > 8) gs2 = (gs2 << 16) | (gs1 >> 48);
            if (LV > 4) gs1 = (gs1 << 16) | (gs0 >> 48);
            gs0 = (gs0 << 16) | ((uint32_t)hi << 8) | (uint32_t)ng;
            nr_step(D, LIST, F, R - ng, ng);
            x += ng;
            ++d;
            g = 0;
        } else if (d == depth) {
            d = -1;
        } else {
            --d;
            const uint32_t pk = (uint32_t)(gs0 & 0xFFFFu);
            g = (int)(pk & 0xFFu);
            hi = (int)(pk >> 8);
            gs0 >>= 16;
            if (LV > 4) { gs0 |= gs1 << 48; gs1 >>= 16; }
            if (LV > 8) { gs1 |= gs2 << 48; gs2 >>= 16; }
            GB_UNROLL for (int i = 0; i < K; ++i) { D[i] &= ~LIST[i]; F[i] = st[0][i]; }
            GB_UNROLL for (int k = 0; k < LV - 1; ++k) GB_UNROLL for (int i = 0; i < K; ++i) st[k][i] = st[k + 1][i];
            gb_clr(D, R);
            gb_shr(LIST, g);
            LIST[0] &= ~1u;
            x -= g;
        }
    }
}

#endif /* GOLOMB_NARROW_H */
