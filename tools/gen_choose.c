/* Generates data/choose16.bin (see include/choose.h).
 *
 * For every m, all m-mark Golomb rulers up to length cap[m] are enumerated
 * and the minimum length is recorded per set of small distances (1..16) they
 * use.  A subset-minimum transform then gives, for every set of allowed
 * distances, the shortest such ruler.  Entries without a ruler up to the cap
 * get cap+1, which is still a valid lower bound. */
#include "choose.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NMASK (1u << CHOOSE_BITS)
typedef unsigned __int128 u128;

/* Optimal lengths of the smaller rulers, used only to prune the enumeration. */
static const int OGR[CHOOSE_MAX_M + 1] = {0, 0, 1, 3, 6, 11, 17, 25, 34, 44, 55, 72};
static const int CAP[CHOOSE_MAX_M + 1] = {0, 0, 20, 40, 70, 100, 100, 74, 65, 62, 66, 77};

static void enumerate(int m, int cap, int d, int *pos, u128 used, uint8_t *best)
{
    if (d == m) {
        const unsigned k = (unsigned)(used >> 1) & (NMASK - 1u);
        if (pos[m - 1] < best[k]) best[k] = (uint8_t)pos[m - 1];
        return;
    }
    const int hi = cap - OGR[m - d];
    for (int y = pos[d - 1] + 1; y <= hi; ++y) {
        u128 add = 0;
        int j = d - 1;
        for (; j >= 0; --j) {
            const int dist = y - pos[j];
            if ((used >> dist) & 1) break;
            add |= (u128)1 << dist;
        }
        if (j >= 0) continue;
        pos[d] = y;
        enumerate(m, cap, d + 1, pos, used | add, best);
    }
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "data/choose16.bin";
    uint8_t *tab = calloc(CHOOSE_BYTES, 1);
    if (!tab) return 1;
    for (int m = 2; m <= CHOOSE_MAX_M; ++m) {
        const int cap = CAP[m];
        uint8_t *best = malloc(NMASK);
        if (!best) return 1;
        memset(best, cap + 1, NMASK);
#pragma omp parallel
        {
            uint8_t *loc = malloc(NMASK);
            if (!loc) abort();
            memset(loc, cap + 1, NMASK);
#pragma omp for schedule(dynamic, 1)
            for (int s = 1; s <= cap - OGR[m - 1]; ++s) {
                int pos[CHOOSE_MAX_M + 1] = {0, s};
                enumerate(m, cap, 2, pos, (u128)1 << s, loc);
            }
#pragma omp critical
            for (unsigned i = 0; i < NMASK; ++i)
                if (loc[i] < best[i]) best[i] = loc[i];
            free(loc);
        }
        for (int j = 0; j < CHOOSE_BITS; ++j)
            for (unsigned i = 0; i < NMASK; ++i)
                if (((i >> j) & 1u) && best[i ^ (1u << j)] < best[i]) best[i] = best[i ^ (1u << j)];
        /* best[allowed] -> table[forbidden] */
        for (unsigned i = 0; i < NMASK; ++i)
            tab[((size_t)m << CHOOSE_BITS) | i] = best[~i & (NMASK - 1u)];
        free(best);
        if (tab[(size_t)m << CHOOSE_BITS] != OGR[m]) {
            fprintf(stderr, "m=%d: unrestricted minimum %d != %d\n", m, tab[(size_t)m << CHOOSE_BITS], OGR[m]);
            return 1;
        }
        printf("m=%d cap=%d ok\n", m, cap);
        fflush(stdout);
    }
    choose_header_t h;
    memcpy(h.magic, "GCHOOSE1", 8);
    h.bits = CHOOSE_BITS;
    h.max_m = CHOOSE_MAX_M;
    h.fnv1a = choose_fnv1a(tab, CHOOSE_BYTES);
    FILE *fp = fopen(path, "wb");
    if (!fp || fwrite(&h, sizeof h, 1, fp) != 1 || fwrite(tab, 1, CHOOSE_BYTES, fp) != CHOOSE_BYTES || fclose(fp) != 0) {
        perror(path);
        return 1;
    }
    free(tab);
    return 0;
}
