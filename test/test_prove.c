/* Constructions and proof driver, including the resume file. */
#include "prove.h"

#include <stdio.h>

const char *g_cp_path = NULL;
int g_cp_interval_sec = 60;

static int g_calls, g_fail_at;

static int search(int n, int L, ruler_t *out)
{
    ++g_calls;
    if (L == g_fail_at) return -1;
    return solve_golomb_traditional_opt_mt(n, L, out, false) ? 1 : 0;
}

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d n=%d: %s\n", __LINE__, n, #c); ++bad; } } while (0)

int main(void)
{
    int bad = 0;
    for (int n = 3; n <= 28; ++n) {
        ruler_t r;
        const int opt = lut_lookup_by_marks(n)->length;
        CHECK(construct_golomb(n, &r));
        CHECK(is_golomb_ruler(&r) && r.marks == n && r.length >= opt);
        if (n >= 17) CHECK(r.length == opt);
    }
    for (int n = 3; n <= 13; ++n) {
        ruler_t r;
        prove_info_t info;
        const int opt = lut_lookup_by_marks(n)->length;
        CHECK(prove_optimal(n, NULL, search, &r, &info));
        CHECK(is_golomb_ruler(&r) && r.length == opt && info.last == opt - 1);
    }
    /* interrupted at L=80, then resumed; a foreign or damaged file is refused */
    {
        const int n = 12;
        const char *f = "/tmp/golomb_test_prove.txt";
        ruler_t r;
        prove_info_t info;
        remove(f);
        g_fail_at = 80;
        CHECK(!prove_optimal(n, f, search, &r, &info));
        g_fail_at = 0;
        g_calls = 0;
        CHECK(prove_optimal(n, f, search, &r, &info));
        CHECK(r.length == 85 && info.first == 73 && info.resumed == 7 && g_calls <= 6);
        CHECK(!prove_optimal(11, f, search, &r, &info));
        FILE *fp = fopen(f, "a");
        if (fp) { fputs("L=99 excluded seconds=0.1\n", fp); fclose(fp); }
        CHECK(!prove_optimal(n, f, search, &r, &info));
        remove(f);
    }
    if (bad) return 1;
    puts("prove: PASS");
    return 0;
}
