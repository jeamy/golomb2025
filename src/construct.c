/* Algebraic (modular) Golomb ruler constructions, see include/prove.h.
 *
 * GF(p^k) is represented by its power table: val[i] is x^i written as a
 * base-p number, idx[] is the inverse (discrete logarithm).
 *   Singer:      q+1 residues mod q^2+q+1  {0} u {log(x+s)} in GF(q^3)
 *   Bose-Chowla: q   residues mod q^2-1    {log(x+s)}       in GF(q^2)
 *   Ruzsa:       p-1 residues mod p(p-1)
 * with s running over the subfield GF(q).  All differences are distinct
 * modulo M, so any window of a multiplied and rotated set is a Golomb ruler. */
#include "prove.h"

#include <stdlib.h>
#include <string.h>

#define MAX_FIELD 60000 /* q^3 for q <= 37 */
#define MAX_K 24

static int gcd_int(int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }

/* q = p^e ? */
static bool prime_power(int q, int *p, int *e)
{
    if (q < 2) return false;
    int d = 2;
    while (q % d) ++d;
    *p = d;
    *e = 0;
    while (q % d == 0) { q /= d; ++*e; }
    return q == 1;
}

/* Power table of GF(p^k); searches a primitive polynomial by brute force. */
static bool build_field(int p, int k, int size, int *val, int *idx)
{
    int c[MAX_K];
    for (int code = 1; code < size; ++code) {
        for (int i = 0, t = code; i < k; ++i, t /= p) c[i] = t % p;
        if (c[0] == 0) continue;
        int v[MAX_K] = {0};
        v[0] = 1;
        for (int i = 0; i < size; ++i) idx[i] = -1;
        int len = 0;
        for (;;) {
            int num = 0;
            for (int i = k - 1; i >= 0; --i) num = num * p + v[i];
            if (idx[num] >= 0) break;
            idx[num] = len;
            val[len++] = num;
            const int top = v[k - 1];
            for (int i = k - 1; i > 0; --i) v[i] = v[i - 1];
            v[0] = 0;
            for (int i = 0; i < k; ++i) v[i] = (v[i] + (p - 1) * top * c[i]) % p;
        }
        if (len == size - 1) return true;
    }
    return false;
}

static int add_digits(int a, int b, int p)
{
    int r = 0;
    for (int w = 1; a || b; w *= p, a /= p, b /= p) r += (a % p + b % p) % p * w;
    return r;
}

/* deg = 3: Singer, deg = 2: Bose-Chowla.  Returns the number of residues. */
static int field_set(int q, int p, int e, int deg, int *set, int *mod)
{
    int size = 1;
    for (int i = 0; i < deg; ++i) size *= q;
    if (size > MAX_FIELD) return 0;
    int *val = malloc((size_t)size * sizeof *val);
    int *idx = malloc((size_t)size * sizeof *idx);
    int cnt = 0;
    if (val && idx && build_field(p, e * deg, size, val, idx)) {
        const int sub = (size - 1) / (q - 1); /* GF(q)* = powers of x^sub */
        *mod = deg == 3 ? sub : size - 1;
        if (deg == 3) set[cnt++] = 0;
        set[cnt++] = 1; /* s = 0: log x */
        for (int i = 0; i < q - 1; ++i)
            set[cnt++] = idx[add_digits(val[1], val[i * sub], p)] % *mod;
    }
    free(val);
    free(idx);
    return cnt;
}

static int ruzsa_set(int p, int *set, int *mod)
{
    int g = 2;
    for (; g < p; ++g) {
        int ord = 1;
        for (int x = g; x != 1; x = x * g % p) ++ord;
        if (ord == p - 1) break;
    }
    if (g >= p) return 0;
    *mod = p * (p - 1);
    for (int i = 1, x = g; i < p; ++i, x = x * g % p)
        set[i - 1] = (p * i + (p - 1) * x) % *mod;
    return p - 1;
}

static int cmp_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

/* Shortest n-mark window over all multiples of the residue set. */
static void scan_windows(const int *set, int k, int mod, int n, ruler_t *best)
{
    if (k < n) return;
    int t[128];
    for (int m = 1; m <= mod / 2; ++m) {
        if (gcd_int(m, mod) != 1) continue;
        for (int i = 0; i < k; ++i) t[i] = (int)((long long)set[i] * m % mod);
        qsort(t, (size_t)k, sizeof(int), cmp_int);
        for (int i = 0; i < k; ++i) t[k + i] = t[i] + mod;
        for (int i = 0; i < k; ++i) {
            const int len = t[i + n - 1] - t[i];
            if (len >= best->length) continue;
            ruler_t r = {0};
            r.marks = n;
            r.length = len;
            for (int j = 0; j < n; ++j) r.pos[j] = t[i + j] - t[i];
            if (is_golomb_ruler(&r)) *best = r;
        }
    }
}

bool is_golomb_ruler(const ruler_t *r)
{
    const int n = r->marks;
    if (n < 2 || n > MAX_MARKS || r->length > MAX_LEN_BITSET ||
        r->pos[0] != 0 || r->pos[n - 1] != r->length)
        return false;
    bool seen[MAX_LEN_BITSET + 1] = {false};
    for (int j = 1; j < n; ++j) {
        if (r->pos[j] <= r->pos[j - 1]) return false;
        for (int i = 0; i < j; ++i) {
            const int d = r->pos[j] - r->pos[i];
            if (seen[d]) return false;
            seen[d] = true;
        }
    }
    return true;
}

bool construct_golomb(int n, ruler_t *out)
{
    if (n < 3 || n > MAX_MARKS) return false;
    ruler_t best = {0};
    best.length = MAX_LEN_BITSET + 1;
    int set[64], mod = 0, p, e;
    for (int q = n - 1; q <= n + 6; ++q) {
        if (!prime_power(q, &p, &e)) continue;
        int k = field_set(q, p, e, 3, set, &mod);
        scan_windows(set, k, mod, n, &best);
        k = field_set(q, p, e, 2, set, &mod);
        scan_windows(set, k, mod, n, &best);
        if (e == 1 && q > 2) {
            k = ruzsa_set(q, set, &mod);
            scan_windows(set, k, mod, n, &best);
        }
    }
    if (best.length > MAX_LEN_BITSET) return false;
    if (best.pos[1] > best.length - best.pos[n - 2]) {
        const ruler_t m = best;
        for (int i = 0; i < n; ++i) best.pos[i] = m.length - m.pos[n - 1 - i];
    }
    *out = best;
    return true;
}
