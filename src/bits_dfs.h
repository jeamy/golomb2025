/* Bit-parallel endpoint-aware DFS for masks of BW 64-bit words (L < 64*BW).
 *
 * Template header: solver_traditional_opt.c includes it once per word count
 * with BW defined.  Same state and recurrences as nvidia/golomb_bits.h:
 *   D      used distances
 *   LIST   bit k <=> x-k is a placed mark (k >= 1)
 *   MARKS  bit p <=> p is a placed mark
 *   F      bit g <=> the next mark must not be placed at x+g
 * Expects seg_bound(), mid_gap_limit() and MAX_MARKS from the includer. */

#define BFN2(name, w) name##_w##w
#define BFN1(name, w) BFN2(name, w)
#define BFN(name) BFN1(name, BW)
#define EACH_WORD for (int i = 0; i < BW; ++i)

static inline void BFN(shr)(uint64_t *a, int s)
{
    const int q = s >> 6, r = s & 63;
    EACH_WORD {
        const uint64_t lo = i + q < BW ? a[i + q] : 0;
        const uint64_t hi = i + q + 1 < BW ? a[i + q + 1] : 0;
        a[i] = r ? (lo >> r) | (hi << (64 - r)) : lo;
    }
}

static inline void BFN(shl)(uint64_t *a, int s)
{
    const int q = s >> 6, r = s & 63;
    for (int i = BW - 1; i >= 0; --i) {
        const uint64_t hi = i - q >= 0 ? a[i - q] : 0;
        const uint64_t lo = i - q - 1 >= 0 ? a[i - q - 1] : 0;
        a[i] = r ? (hi << r) | (lo >> (64 - r)) : hi;
    }
}

/* Lowest clear bit of F in [lo, hi], or -1 (lo >= 1, hi < 64*BW). */
static inline int BFN(next_free)(const uint64_t *F, int lo, int hi)
{
    if (lo > hi) return -1;
    int i = lo >> 6;
    uint64_t m = ~F[i] & (~0ULL << (lo & 63));
    while (!m) {
        if (++i > hi >> 6) return -1;
        m = ~F[i];
    }
    const int b = 64 * i + __builtin_ctzll(m);
    return b <= hi ? b : -1;
}

/* Highest clear bit of F in [1, hi], or -1. */
static inline int BFN(prev_free)(const uint64_t *F, int hi)
{
    if (hi < 1) return -1;
    int i = hi >> 6;
    uint64_t m = ~F[i] & (~0ULL >> (63 - (hi & 63)));
    while (!m) {
        if (--i < 0) return -1;
        m = ~F[i];
    }
    const int b = 64 * i + 63 - __builtin_clzll(m);
    return b >= 1 ? b : -1;
}

static inline int BFN(count_free)(const uint64_t *F, int hi)
{
    int c = 0;
    for (int i = 0; 64 * i <= hi; ++i) {
        uint64_t m = ~F[i];
        if (i == 0) m &= ~1ULL;
        if (hi < 64 * i + 63) m &= ~0ULL >> (63 - (hi & 63));
        c += __builtin_popcountll(m);
    }
    return c;
}

/* Sum of the k smallest unused distances, or cap+1 once it must exceed cap. */
static inline int BFN(sum_free)(const uint64_t *D, int k, int cap)
{
    int sum = 0;
    if (k <= 0) return 0;
    EACH_WORD {
        if (sum + k * (64 * i) + ((k * (k - 1)) >> 1) > cap) return cap + 1;
        uint64_t m = ~D[i];
        if (i == 0) m &= ~1ULL;
        while (m) {
            const int d0 = 64 * i + __builtin_ctzll(m);
            sum += d0;
            --k;
            if (sum + k * d0 + ((k * (k + 1)) >> 1) > cap) return cap + 1;
            if (k == 0) return sum;
            m &= m - 1;
        }
    }
    return cap + 1;
}

/* F of the child node y = x+ng, without changing the parent state. */
static inline void BFN(child_mask)(uint64_t *Fl, const uint64_t *D, const uint64_t *LIST,
                                   const uint64_t *MARKS, const uint64_t *F, int L, int y, int ng)
{
    uint64_t T[BW], E[BW];
    const int e = L - y, sh = L - 2 * y;
    EACH_WORD { Fl[i] = F[i]; T[i] = LIST[i]; E[i] = MARKS[i]; }
    T[0] |= 1;
    BFN(shl)(T, ng);
    BFN(shr)(Fl, ng);
    if (sh >= 0) BFN(shl)(E, sh); else BFN(shr)(E, -sh);
    EACH_WORD Fl[i] |= D[i] | T[i] | E[i];
    Fl[e >> 6] |= 1ULL << (e & 63);
    if (!(e & 1)) Fl[e >> 7] |= 1ULL << ((e >> 1) & 63);
}

static inline void BFN(step)(uint64_t *D, uint64_t *LIST, uint64_t *MARKS, uint64_t *F,
                             int L, int y, int ng)
{
    uint64_t E[BW];
    const int e = L - y, sh = L - 2 * y;
    LIST[0] |= 1;
    BFN(shl)(LIST, ng);
    EACH_WORD { D[i] |= LIST[i]; E[i] = MARKS[i]; }
    D[e >> 6] |= 1ULL << (e & 63);
    if (sh >= 0) BFN(shl)(E, sh); else BFN(shr)(E, -sh);
    MARKS[y >> 6] |= 1ULL << (y & 63);
    BFN(shr)(F, ng);
    EACH_WORD F[i] |= D[i] | E[i];
    if (!(e & 1)) F[e >> 7] |= 1ULL << ((e >> 1) & 63);
}

/* Complete pos[0..depth-1] to an n-mark ruler of length L (n >= 4).
 * Without count: true and pos filled on the first hit.  With count: every
 * completion is added to *count and false is returned. */
static bool BFN(dfs_bits)(int depth, int n, int L, int *pos, const int *ogr, const uint8_t *ch,
                          bool mirror, volatile int *found_flag, long long *count)
{
    if (depth < 1 || depth > n - 1 || L >= 64 * BW) return false;
    uint64_t D[BW] = {0}, LIST[BW] = {0}, MARKS[BW] = {0}, F[BW] = {0};
    D[L >> 6] |= 1ULL << (L & 63);
    MARKS[0] = 1;
    if (!(L & 1)) F[L >> 7] |= 1ULL << ((L >> 1) & 63);

    int x = 0;
    for (int a = 1; a < depth; ++a) {
        const int y = pos[a], ng = y - x;
        if (ng <= 0 || y >= L || ((F[ng >> 6] >> (ng & 63)) & 1)) return false;
        if (mirror && ng > mid_gap_limit(n, L, a, x, ogr)) return false;
        BFN(step)(D, LIST, MARKS, F, L, y, ng);
        x = y;
    }
    if (depth == n - 1) {
        pos[n - 1] = L;
        if (count) { ++*count; return false; }
        return true;
    }
    if (depth == n - 2) {
        int hi = L - 1 - x;
        if (mirror) {
            const int q = mid_gap_limit(n, L, depth, x, ogr);
            if (q < hi) hi = q;
        }
        if (hi < 1) return false;
        if (count) { *count += BFN(count_free)(F, hi); return false; }
        const int ng = BFN(next_free)(F, 1, hi);
        if (ng < 0) return false;
        pos[n - 2] = x + ng;
        pos[n - 1] = L;
        return true;
    }

    uint64_t Fst[MAX_MARKS][BW];
    int hi_st[MAX_MARKS], gz_st[MAX_MARKS];
    int d = depth, g = 0, hi = 0, gz = 0;
    unsigned int steps = 0;

    for (;;) {
        if (found_flag && ((++steps & 1023u) == 0u) && *found_flag) return false;
        int ng = -1;
        if (g == 0) {
            const unsigned mask = (unsigned)(D[0] >> 1) & ((1u << CHOOSE_BITS) - 1u);
            hi = L - seg_bound(ch, ogr, n, n - d, mask) - x;
            /* gz: largest legal gap to the last inner mark */
            gz = BFN(prev_free)(F, L - 1 - x);
            const int hi_m = gz - seg_bound(ch, ogr, n, n - 1 - d, mask);
            if (hi_m < hi) hi = hi_m;
            if (mirror) {
                const int q = mid_gap_limit(n, L, d, x, ogr);
                if (q < hi) hi = q;
            }
            /* [x, L] itself: its own span L-x is in D, so the table applies
             * only when that distance is outside the mask. */
            if (L - x > CHOOSE_BITS && L - x < seg_bound(ch, ogr, n, n - d + 1, mask)) hi = 0;
            ng = BFN(next_free)(F, 1, hi);
            if (ng >= 0) {
                const int sf = BFN(sum_free)(D, n - 1 - d, L - x - ng);
                if (sf > L - x - ng) ng = -1;
                else if (L - sf - x < hi) hi = L - sf - x;
            }
        } else {
            ng = BFN(next_free)(F, g + 1, hi);
        }

        if (d == n - 3) {
            for (; ng >= 0; ng = BFN(next_free)(F, ng + 1, hi)) {
                const int y = x + ng, hi_leaf = gz - ng;
                int hit = -1;
                if (hi_leaf <= 63 && !count) {
                    /* common case: only word 0 of the child mask matters */
                    const int e = L - y, sh = L - 2 * y, q = ng >> 6, r = ng & 63;
                    uint64_t f0 = F[q] >> r;
                    if (r && q + 1 < BW) f0 |= F[q + 1] << (64 - r);
                    f0 |= D[0];
                    if (ng < 64) f0 |= (LIST[0] | 1ULL) << ng;
                    if (sh >= 0) {
                        if (sh < 64) f0 |= MARKS[0] << sh;
                    } else {
                        const int mq = -sh >> 6, mr = -sh & 63;
                        f0 |= MARKS[mq] >> mr;
                        if (mr && mq + 1 < BW) f0 |= MARKS[mq + 1] << (64 - mr);
                    }
                    if (e < 64) f0 |= 1ULL << e;
                    if (!(e & 1) && e < 128) f0 |= 1ULL << (e >> 1);
                    const uint64_t m = ~f0 & ~1ULL & (~0ULL >> (63 - hi_leaf));
                    if (m) hit = __builtin_ctzll(m);
                } else {
                    uint64_t Fl[BW];
                    BFN(child_mask)(Fl, D, LIST, MARKS, F, L, y, ng);
                    if (count) *count += BFN(count_free)(Fl, hi_leaf);
                    else hit = BFN(next_free)(Fl, 1, hi_leaf);
                }
                if (hit >= 0) {
                    pos[n - 3] = y;
                    pos[n - 2] = y + hit;
                    pos[n - 1] = L;
                    return true;
                }
            }
        }

        if (ng >= 0) {
            const int y = x + ng;
            EACH_WORD Fst[d][i] = F[i];
            hi_st[d] = hi;
            gz_st[d] = gz;
            pos[d] = y;
            BFN(step)(D, LIST, MARKS, F, L, y, ng);
            x = y;
            ++d;
            g = 0;
        } else {
            if (d == depth) return false;
            --d;
            const int y = x, e = L - y;
            g = y - pos[d - 1];
            EACH_WORD { F[i] = Fst[d][i]; D[i] &= ~LIST[i]; }
            hi = hi_st[d];
            gz = gz_st[d];
            D[e >> 6] &= ~(1ULL << (e & 63));
            MARKS[y >> 6] &= ~(1ULL << (y & 63));
            BFN(shr)(LIST, g);
            LIST[0] &= ~1ULL;
            x = y - g;
        }
    }
}

#undef EACH_WORD
#undef BFN
#undef BFN1
#undef BFN2
#undef BW
