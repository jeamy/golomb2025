#ifndef GOLOMB_H
#define GOLOMB_H

#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>

#define MAX_MARKS 32   /* maximal unterstützte Markierungen */
#ifndef MAX_LEN_BITSET
#define MAX_LEN_BITSET 600   /* upper search bound for length */
#endif

/* derived: number of 64-bit words needed, plus guard to avoid out-of-bounds gathers */
#define BS_WORDS   ((MAX_LEN_BITSET >> 6) + 2)
#ifndef __has_attribute
#define __has_attribute(x) 0
#endif


/* Representation of a Golomb ruler */
typedef struct {
    int length;                 /* last mark position (ruler length) */
    int marks;                  /* number of marks */
    int pos[MAX_MARKS];         /* ascending mark positions (pos[0] == 0) */
} ruler_t;

/*--------- LUT API (lut.c) ----------------------------------------------*/

/* Returns pointer to optimal ruler by length or NULL if unknown */
const ruler_t *lut_lookup_by_length(int length);
/* Returns pointer to optimal ruler by mark count (order) or NULL if unknown */
const ruler_t *lut_lookup_by_marks(int marks);

/* Prints a ruler to stdout */
void print_ruler(const ruler_t *r);

/*--------- Solver API (solver.c) ----------------------------------------*/

/* Recursive branch&bound search function, now public */
bool dfs(int depth, int n, int target_len, int *pos, uint64_t *dist_bs, bool verbose);

/*
 * Attempts to find an optimal ruler of given mark count n and maximum length L.
 * On success, writes result into out and returns true; else returns false.
 */
bool solve_golomb(int n, int target_length, ruler_t *out, bool verbose);

/* Traditional optimized: endpoint-aware branch & bound (right endpoint L fixed,
 * distance to L checked immediately for earlier pruning). Honest classical DFS. */
bool solve_golomb_traditional_opt(int n, int target_length, ruler_t *out, bool verbose);
/* Endpoint-aware DFS split across valid (second, third) prefixes.  This path
 * deliberately does not use LUT positions; target_length is its only input
 * from a possible LUT caller. */
bool solve_golomb_traditional_opt_mt(int n, int target_length, ruler_t *out, bool verbose);
/* Number of n-mark rulers of exactly this length, mirror images counted once
 * (n >= 5; -1 on invalid arguments).  Used to validate the exact pruning. */
long long count_golomb_traditional_opt(int n, int target_length);
/* Continue an endpoint-aware search from an already valid partial ruler. */
bool dfs_endpoint_from_state(int depth, int n, int target_length,
                             int *pos, uint64_t *dist_bs, bool verbose);

/* Multi-threaded variant (OpenMP). Explores top-level branches in parallel. */
bool solve_golomb_mt(int n, int target_length, ruler_t *out, bool verbose);
/* Dynamic OpenMP task-based solver (enable with -d) */
bool solve_golomb_mt_dyn(int n, int target_length, ruler_t *out, bool verbose);

/* Creative solver (now queue-based) */
bool solve_golomb_creative(int n, int target_length, ruler_t *out, bool verbose);

/* Physics-based solver: Simulated Annealing + Velocity Verlet integration */
bool solve_golomb_physics(int n, int target_length, ruler_t *out, bool verbose);

/* Evolutionary solver: Genetic algorithm with distance-aware crossover */
bool solve_golomb_evolutionary(int n, int target_length, ruler_t *out, bool verbose);

/* NASM assembler solver (-mpa): LUT fast-lane, no checkpoint */
bool solve_golomb_mt_asm(int n, int target_length, ruler_t *out, int verbose);


/* Global runtime flag: 1 => use AVX2 SIMD path where available */
extern bool g_use_simd;

/* Checkpoint/Resume control (used by -mp solver). If g_cp_path != NULL, the
 * solver periodically writes progress and can resume from that file. Interval
 * is in seconds (default 60). */
extern const char *g_cp_path;
extern int g_cp_interval_sec;

#endif /* GOLOMB_H */
