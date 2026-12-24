#include "golomb.h"

#include <stdbool.h>
#include <stdio.h>

/* solver.c references these globals even though this test only exercises the
 * endpoint-aware implementations. */
const char *g_cp_path = NULL;
int g_cp_interval_sec = 60;

static bool valid_ruler(const ruler_t *r, int n, int length)
{
    if (r->marks != n || r->length != length || r->pos[0] != 0 ||
        r->pos[n - 1] != length)
        return false;

    bool seen[MAX_LEN_BITSET + 1] = {false};
    for (int i = 1; i < n; ++i)
        if (r->pos[i] <= r->pos[i - 1])
            return false;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            const int d = r->pos[j] - r->pos[i];
            if (d <= 0 || d > MAX_LEN_BITSET || seen[d])
                return false;
            seen[d] = true;
        }
    return true;
}

/* Plain reference: count all rulers (both mirror images) without any bound. */
static long long naive_count(int d, int n, int L, int *pos, unsigned char *used)
{
    if (d == n - 1) {
        /* last mark is L */
        long long ok = 1;
        int k = 0;
        for (; k < d; ++k) {
            const int dist = L - pos[k];
            if (used[dist]) { ok = 0; break; }
            used[dist] = 1;
        }
        while (k-- > 0) used[L - pos[k]] = 0;
        return ok;
    }
    long long sum = 0;
    for (int y = pos[d - 1] + 1; y < L; ++y) {
        int k = 0;
        for (; k < d; ++k) {
            if (used[y - pos[k]]) break;
            used[y - pos[k]] = 1;
        }
        if (k == d) {
            pos[d] = y;
            sum += naive_count(d + 1, n, L, pos, used);
        }
        while (k-- > 0) used[y - pos[k]] = 0;
    }
    return sum;
}

int main(void)
{
    int failures = 0;

    /* Every pruning rule must keep exactly one of each mirror pair. */
    for (int n = 5; n <= 10; ++n) {
        const int L0 = lut_lookup_by_marks(n)->length;
        const int last = n <= 8 ? L0 + 12 : L0 + 3;
        for (int L = L0 - 1; L <= last; ++L) {
            int pos[MAX_MARKS] = {0};
            unsigned char used[MAX_LEN_BITSET + 1] = {0};
            const long long want = naive_count(1, n, L, pos, used);
            const long long got = count_golomb_traditional_opt(n, L);
            if (want != 2 * got) {
                fprintf(stderr, "count n=%d L=%d: naive %lld, solver 2*%lld\n", n, L, want, got);
                ++failures;
            }
        }
    }
    /* Mask widths of 3, 4 and 5 words: short rulers in long lengths. */
    for (int L = 120; L <= 260; L += 7) {
        int pos[MAX_MARKS] = {0};
        unsigned char used[MAX_LEN_BITSET + 1] = {0};
        const long long want = naive_count(1, 5, L, pos, used);
        const long long got = count_golomb_traditional_opt(5, L);
        if (want != 2 * got) {
            fprintf(stderr, "count n=5 L=%d: naive %lld, solver 2*%lld\n", L, want, got);
            ++failures;
        }
    }
    for (int n = 4; n <= 12; ++n) {
        const ruler_t *ref = lut_lookup_by_marks(n);
        ruler_t single = {0};
        ruler_t parallel = {0};
        if (!ref ||
            !solve_golomb_traditional_opt(n, ref->length, &single, false) ||
            !solve_golomb_traditional_opt_mt(n, ref->length, &parallel, false) ||
            !valid_ruler(&single, n, ref->length) ||
            !valid_ruler(&parallel, n, ref->length)) {
            fprintf(stderr, "n=%d failed at L=%d\n", n, ref ? ref->length : -1);
            ++failures;
        }
    }

    /* The LUT is only an oracle for the accepted endpoint; both exact paths
     * must reject shorter lengths without reading any reference positions. */
    for (int n = 4; n <= 10; ++n) {
        const ruler_t *ref = lut_lookup_by_marks(n);
        ruler_t result = {0};
        if (!ref || solve_golomb_traditional_opt_mt(n, ref->length - 1, &result, false)) {
            fprintf(stderr, "n=%d unexpectedly solved L=%d\n", n, ref ? ref->length - 1 : -1);
            ++failures;
        }
    }

    if (failures) return 1;
    puts("endpoint parallel regression: PASS");
    return 0;
}
