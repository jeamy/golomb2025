#ifndef GOLOMB_PROVE_H
#define GOLOMB_PROVE_H

#include "golomb.h"

/* Shortest n-mark ruler obtainable from the Singer, Bose-Chowla and Ruzsa
 * modular constructions (all multipliers and windows).  Usually short and
 * often optimal, but never a proof of optimality.  False if none exists. */
bool construct_golomb(int n, ruler_t *out);

/* Exhaustive search at exactly length L:
 * 1 = ruler found (stored in out), 0 = none exists, -1 = search failed. */
typedef int (*prove_search_fn)(int n, int L, ruler_t *out);

typedef struct {
    int first;      /* first length that had to be excluded */
    int last;       /* last excluded length (first-1 if none) */
    int resumed;    /* lengths taken over from the progress file */
    bool from_construction; /* the optimum is the constructed ruler */
} prove_info_t;

/* Determine an optimal n-mark ruler without using the LUT entry of n: exclude
 * every length from OGR(n-1)+1 upwards until a ruler is found or the length
 * of the constructed ruler is reached.  Relies on the LUT lengths for fewer
 * than n marks.  `progress` (optional) is a text file that records excluded
 * lengths and lets an interrupted proof continue.  False on any failure. */
bool prove_optimal(int n, const char *progress, prove_search_fn search,
                   ruler_t *out, prove_info_t *info);

bool is_golomb_ruler(const ruler_t *r);

#endif /* GOLOMB_PROVE_H */
