/* ==========================================================================
 * SOLVER.C — Core Branch-and-Bound DFS Solver with OpenMP Parallelization
 * ==========================================================================
 *
 * This file contains:
 *   1. The standard recursive DFS solver (solve_golomb / dfs) that places
 *      marks left-to-right and backtracks on duplicate distances.
 *   2. The multi-threaded static solver (solve_golomb_mt / -mp) that
 *      parallelizes over the first two decision levels (second, third mark)
 *      using OpenMP taskloop with optional LUT-guided candidate ordering.
 *   3. The dynamic task solver (solve_golomb_mt_dyn / -d) using recursive
 *      OpenMP tasks with cancellation.
 *   4. Checkpointing support for the -mp solver (binary bitset of processed
 *      candidate pairs, periodic flushing).
 *   5. SIMD distance-checking helpers (AVX2 gather, AVX-512, ASM backends).
 *
 * Distance tracking:
 *   All solvers use a bitset (uint64_t dist_bs[BS_WORDS]) where bit `d`
 *   is set iff distance `d` already appears in the current partial ruler.
 *   This allows O(1) duplicate detection per distance.
 * ========================================================================== */

#include "golomb.h"
#include <string.h>
#include <immintrin.h> /* AVX2 intrinsics */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>

/* ==================== Checkpointing helpers ==================== */
typedef struct {
    char magic[4];      /* "GRCP" */
    uint32_t version;   /* 1 */
    uint32_t n;
    uint32_t L;
    uint64_t total;
    uint32_t hint_s;
    uint32_t hint_t;
    uint32_t hint_used; /* 0/1 */
} cp_header_t;

#ifdef _OPENMP
static int cp_load_file(const char *path,
                        int n,
                        int target_length,
                        long long total,
                        int hint_s,
                        int hint_t,
                        int hint_used,
                        uint32_t *done_words,
                        size_t words)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    cp_header_t h;
    size_t r = fread(&h, 1, sizeof h, fp);
    if (r != sizeof h || memcmp(h.magic, "GRCP", 4) != 0 || h.version != 1) { fclose(fp); return 0; }
    if (h.n != (uint32_t)n || h.L != (uint32_t)target_length || h.total != (uint64_t)total) { fclose(fp); return 0; }
    if (h.hint_s != (uint32_t)hint_s || h.hint_t != (uint32_t)hint_t || h.hint_used != (uint32_t)hint_used) { fclose(fp); return 0; }
    size_t want = words * sizeof(uint32_t);
    r = fread(done_words, 1, want, fp);
    fclose(fp);
    return r == want;
}

static int cp_save_file(const char *path,
                        int n,
                        int target_length,
                        long long total,
                        int hint_s,
                        int hint_t,
                        int hint_used,
                        const uint32_t *done_words,
                        size_t words)
{
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return 0;
    cp_header_t h;
    memcpy(h.magic, "GRCP", 4);
    h.version = 1;
    h.n = (uint32_t)n;
    h.L = (uint32_t)target_length;
    h.total = (uint64_t)total;
    h.hint_s = (uint32_t)hint_s;
    h.hint_t = (uint32_t)hint_t;
    h.hint_used = (uint32_t)hint_used;
    size_t w1 = fwrite(&h, 1, sizeof h, fp);
    size_t w2 = fwrite(done_words, 1, words * sizeof(uint32_t), fp);
    int ok = (w1 == sizeof h) && (w2 == words * sizeof(uint32_t));
    if (fclose(fp) != 0) ok = 0;
    if (!ok) { remove(tmp); return 0; }
    if (rename(tmp, path) != 0) { remove(tmp); return 0; }
    return 1;
}
#endif /* _OPENMP */

/* ==================== Optional ASM backends (weak symbols) ====================
 * These are hand-written assembler implementations for the distance-duplicate
 * check. They are weakly linked: if the object file is not present, the
 * pointer remains NULL and the C fallback is used instead. */
extern int test_any_dup8_avx2_asm(const uint64_t *bs, const int *dist8)
        __attribute__((weak));  /* FASM unrolled scalar */
extern int test_any_dup8_avx2_nasm(const uint64_t *bs, const int *dist8)
        __attribute__((weak));  /* NASM AVX2 gather */
extern int test_any_dup8_avx2_gather(const uint64_t *bs, const int *dist8)
        __attribute__((weak));  /* C AVX2 gather */
extern int test_any_dup8_avx512(const uint64_t *bs, const int *dist8)
        __attribute__((weak));
extern bool g_use_asm_fasm;  /* -af flag */
extern bool g_use_asm_nasm;  /* -an flag */

/* Intrinsic C fallback prototype (defined below). */
static inline int test_any_dup8_avx2(const uint64_t *bs, const int *dist8);



/* Cached env check for AVX-512 preference.
 * Initialized once in solver entry points to avoid racy first-use. */
static int g_use_avx512 = 0;
static int g_avx512_inited = 0;

static inline void init_avx512_flag(void)
{
    if (!g_avx512_inited) {
        g_use_avx512 = (getenv("GOLOMB_USE_AVX512") != NULL) ? 1 : 0;
        g_avx512_inited = 1;
    }
}

static inline int use_avx512_cached(void)
{
    return g_use_avx512;
}

/* ---------------------------------------------------------------------------
 * test_any_dup8 -- Runtime dispatch for 8-distance duplicate check.
 *
 * Priority: ASM FASM > ASM NASM > AVX-512 (env) > C AVX2 gather > intrinsic.
 * Returns 1 if ANY of the 8 distances already exists in the bitset.
 * --------------------------------------------------------------------------- */
static inline int test_any_dup8(const uint64_t *bs, const int *dist8)
{
    /* -af flag: FASM unrolled scalar */
    if (g_use_asm_fasm && test_any_dup8_avx2_asm)
        return test_any_dup8_avx2_asm(bs, dist8);
    /* -an flag: NASM AVX2 gather */
    if (g_use_asm_nasm && test_any_dup8_avx2_nasm)
        return test_any_dup8_avx2_nasm(bs, dist8);
    /* Then AVX-512 if explicitly selected via env */
    if (g_use_simd && test_any_dup8_avx512 && use_avx512_cached())
        return test_any_dup8_avx512(bs, dist8);
    /* Then C AVX2 gather (widely supported) */
    if (g_use_simd && test_any_dup8_avx2_gather)
        return test_any_dup8_avx2_gather(bs, dist8);
    return test_any_dup8_avx2(bs, dist8); /* intrinsic fallback */
}


/* ==================== Bitset helpers ==================== */
/* Global runtime flags set by main.c via command-line parsing. */
bool g_use_simd = false;
bool g_use_asm_fasm = false;  /* -af: FASM unrolled scalar */
bool g_use_asm_nasm = false;  /* -an: NASM AVX2 gather */

static inline void set_bit(uint64_t *bs, int idx) { bs[idx >> 6] |= 1ULL << (idx & 63); }
static inline void clr_bit(uint64_t *bs, int idx) { bs[idx >> 6] &= ~(1ULL << (idx & 63)); }
/* Scalar fallback */
static inline int  test_bit_scalar(const uint64_t *bs, int idx) { return (bs[idx >> 6] >> (idx & 63)) & 1ULL; }

/* ---------------------------------------------------------------------------
 * test_any_dup_avx2 -- Check 4 distances in parallel using AVX2 gather.
 *
 * Loads 4 distance indices, gathers the corresponding 64-bit bitset words,
 * tests the appropriate bit in each word, and OR-reduces the result.
 * Returns 1 if ANY of the 4 distances already exists in the bitset.
 * --------------------------------------------------------------------------- */
static inline int test_any_dup_avx2(const uint64_t *bs, const int *dist4)
{
#if defined(__AVX2__)
    /* Load distances */
    __m128i idx32   = _mm_loadu_si128((const __m128i*)dist4);        /* 4 x int32 */
    __m128i words32 = _mm_srli_epi32(idx32, 6);                      /* distance>>6 (word index) */

    /* Gather corresponding 64-bit words from the bitset */
    __m256i words64 = _mm256_i32gather_epi64((const long long*)bs, words32, 8);

    /* words32 is always < BS_WORDS thanks to guard; build masks */
    uint64_t masks_arr[4];
    for (int i = 0; i < 4; ++i) masks_arr[i] = 1ULL << (dist4[i] & 63);
    __m256i masks = _mm256_loadu_si256((const __m256i*)masks_arr);

    /* AND to extract the tested bits, then OR-reduce by testz */
    __m256i dup = _mm256_and_si256(words64, masks);
    return !_mm256_testz_si256(dup, dup);
#else
    (void)bs; (void)dist4; return 0;
#endif
}

/* Wrapper: check 8 distances by calling the 4-distance function twice. */
static inline int test_any_dup8_avx2(const uint64_t *bs, const int *dist8)
{
#if defined(__AVX2__)
    return test_any_dup_avx2(bs, dist8) || test_any_dup_avx2(bs, dist8 + 4);
#else
    (void)bs; (void)dist8; return 0;
#endif
}

#define test_bit(bs, idx) test_bit_scalar((bs), (idx))

/* ===========================================================================
 * dfs -- Recursive branch-and-bound depth-first search.
 *
 * Places marks in ascending order (pos[0] < pos[1] < ... < pos[n-1]).
 * For each candidate position `next`:
 *   1. Compute all distances from `next` to previously placed marks.
 *   2. If any distance already exists in the bitset -> prune (skip).
 *   3. Otherwise commit (set bits), recurse, and rollback on failure.
 *
 * The final mark must land exactly at target_len for the ruler to be valid.
 *
 * Pruning strategies:
 *   - Lower bound: if placing remaining marks 1 apart can't reach target_len,
 *     prune immediately.
 *   - Symmetry break: the second mark (depth==1) is limited to <= L/2.
 *   - SIMD acceleration: when depth >= 8, distances are checked 8 at a time
 *     using AVX2 gather (or ASM backend).
 * =========================================================================== */
bool dfs(int depth, int n, int target_len, int *pos, uint64_t *dist_bs, bool verbose)
{
    if (depth == n)
    {
        /* All n marks placed; valid iff the last mark equals L. */
        return pos[n - 1] == target_len;
    }
    int last = pos[depth - 1];

    /* At depth == n - 1, the final mark MUST land at target_len. */
    int start_next = (depth == n - 1) ? target_len : (last + 1);
    if (start_next <= last)
        return false;

    /* Upper bound for next mark: remaining (n-1-depth) gaps are distinct >= 1. */
    int rem = n - 1 - depth;
    int min_rem_span = rem * (rem + 1) / 2;
    if (rem >= 1 && rem + 1 < n) {
        const ruler_t *sub = lut_lookup_by_marks(rem + 1);
        if (sub && sub->length > min_rem_span)
            min_rem_span = sub->length;
    }
    int max_next = target_len - min_rem_span;
    if (depth == 1)
    {
        int limit = target_len / 2; /* Symmetry break: second mark <= L/2 */
        if (limit < last + 1)
            limit = last + 1;
        if (max_next > limit)
            max_next = limit;
    }
    if (start_next > max_next)
        return false;

    int dists[MAX_MARKS]; /* Pre-computed distances for current candidate */

    for (int next = start_next; next <= max_next; ++next)
    {
        /* Quick scalar pre-check: the gap to the immediate predecessor
         * is the most likely duplicate (smallest new distance). */
        int gap = next - last;
        if (test_bit_scalar(dist_bs, gap))
            continue;

        /* Compute all distances from `next` to every placed mark. */
        bool ok = true;
        for (int i = 0; i < depth; ++i)
            dists[i] = next - pos[i];

        /* Check for duplicates: SIMD path (8 at a time) or scalar. */
        if (g_use_simd && depth >= 8) {
            int i = 0;
            for (; i + 8 <= depth; i += 8) {
                if (test_any_dup8(dist_bs, &dists[i])) { ok = false; break; }
            }
            if (ok) {
                for (; i < depth; ++i) {
                    if (test_bit_scalar(dist_bs, dists[i])) { ok = false; break; }
                }
            }
        } else {
            for (int i = 0; i < depth; ++i) {
                if (test_bit_scalar(dist_bs, dists[i])) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok)
            continue;

        /* Commit: place mark and set all new distance bits. */
        pos[depth] = next;
        for (int i = 0; i < depth; ++i)
            set_bit(dist_bs, dists[i]);

        if (verbose && depth < 6)
            printf("depth %d add %d\n", depth, next);

        if (dfs(depth + 1, n, target_len, pos, dist_bs, verbose))
            return true;

        /* Rollback: clear all distance bits set in this step. */
        for (int i = 0; i < depth; ++i)
            clr_bit(dist_bs, dists[i]);
    }
    return false;
}

/* ---------------------------------------------------------------------------
 * solve_golomb -- Single-threaded entry point.
 *
 * Searches for a Golomb ruler with exactly n marks and length target_length.
 * Returns true and fills `out` if found; false otherwise.
 * --------------------------------------------------------------------------- */
bool solve_golomb(int n, int target_length, ruler_t *out, bool verbose)
{
    if (n > MAX_MARKS || target_length > MAX_LEN_BITSET)
        return false;
    init_avx512_flag();
    int pos[MAX_MARKS] = {0};
    uint64_t dist_bs[BS_WORDS] = {0};

    if (!dfs(1, n, target_length, pos, dist_bs, verbose))
        return false;

    out->marks = n;
    out->length = pos[n - 1];
    memcpy(out->pos, pos, n * sizeof(int));
    return true;
}

/* ===========================================================================
 * MULTI-THREADED STATIC SOLVER (-mp)
 *
 * Parallelization strategy:
 *   1. Enumerate all valid (second, third) mark pairs.
 *   2. Optionally sort them by proximity to the LUT reference pair
 *      (candidates close to the known-optimal pair are tried first).
 *   3. Try the exact LUT pair as a "fast lane" before parallel search.
 *   4. Distribute candidates across threads via OpenMP taskloop.
 *   5. Each thread runs an independent DFS from depth 3 onwards.
 *   6. First thread to find a solution sets a shared flag; others stop.
 *
 * Checkpointing:
 *   A bitset tracks which candidates have been processed. Periodically
 *   flushed to disk (atomic file rename for crash safety). On resume,
 *   already-processed candidates are skipped.
 * =========================================================================== */
#ifdef _OPENMP
#include <omp.h>
#endif


#ifdef _OPENMP
/* File-scope comparator for candidate ordering (avoids GCC nested-function extension,
 * which requires executable stack trampolines incompatible with -Wl,-z,noexecstack). */
typedef struct { int s, t, score; } cand_t;
static int cand_cmp(const void *a, const void *b)
{
    const cand_t *x = (const cand_t*)a;
    const cand_t *y = (const cand_t*)b;
    if (x->score != y->score) return x->score - y->score;
    if (x->s != y->s)         return x->s - y->s;
    return x->t - y->t;
}
#endif

/* ---------------------------------------------------------------------------
 * solve_golomb_mt -- Static multi-threaded solver (OpenMP taskloop).
 *
 * For orders <= 3, delegates to single-threaded solver (overhead not worth it).
 * --------------------------------------------------------------------------- */
bool solve_golomb_mt(int n, int target_length, ruler_t *out, bool verbose)
{
#ifdef _OPENMP
    if (n > MAX_MARKS || target_length > MAX_LEN_BITSET)
        return false;
    init_avx512_flag();
    if (n <= 3)
    {
        return solve_golomb(n, target_length, out, verbose);
    }
    volatile int found = 0; /* shared flag */
    ruler_t res_local;

    int half = target_length / 2; /* symmetry break */
    /* After placing pos[2]=t there are (n-3) further marks, each with min gap 1,
     * so pos[n-1] >= t + (n-3). Hence t <= L - (n-3). */
    int T = target_length - (n - 3);
    int second_max = half;
    if (second_max > T - 1) second_max = T - 1;
    if (second_max < 1) second_max = 1;

    /* If we have a LUT reference for this n, prefer candidates near its (second,third) */
    extern const ruler_t *lut_lookup_by_marks(int);
    const ruler_t *ref = lut_lookup_by_marks(n);

    /* Fast lane: try the exact LUT (second,third) first (positions still solved via DFS). */
    if (ref && !getenv("GOLOMB_NO_HINTS")) {
        int s0 = ref->pos[1];
        int t0 = ref->pos[2];
        if (s0 >= 1 && s0 <= second_max && t0 > s0 && t0 <= T) {
            uint64_t dist_bs0[BS_WORDS] = {0};
            int pos0[MAX_MARKS];
            pos0[0] = 0; pos0[1] = s0; pos0[2] = t0;
            set_bit(dist_bs0, s0);
            int d13 = t0;
            int d23 = t0 - s0;
            if (!test_bit(dist_bs0, d13) && !test_bit(dist_bs0, d23)) {
                set_bit(dist_bs0, d13);
                set_bit(dist_bs0, d23);
                if (dfs(3, n, target_length, pos0, dist_bs0, false)) {
                    out->marks = n;
                    out->length = pos0[n - 1];
                    memcpy(out->pos, pos0, n * sizeof(int));
                    return true;
                }
            }
        }
    }
    long long total = 0;
    /* Worst-case pairs is ~second_max*(T-second_max/2) < 1e6 for our ranges, malloc ok */
    cand_t *cands = NULL;
    if (second_max >= 1) {
        /* count total */
        for (int s = 1; s <= second_max; ++s) {
            int cnt = T - s;
            if (cnt > 0) total += cnt;
        }
        cands = (cand_t*)malloc((size_t)total * sizeof(cand_t));
    }
    long long k = 0;
    int use_hint_order = (ref && !getenv("GOLOMB_NO_HINTS")) ? 1 : 0;
    for (int s = 1; s <= second_max; ++s) {
        for (int t = s + 1; t <= T; ++t) {
            int score = 0;
            if (use_hint_order) {
                int ds = s - ref->pos[1]; if (ds < 0) ds = -ds;
                int dt = t - ref->pos[2]; if (dt < 0) dt = -dt;
                score = ds + dt;
            }
            cands[k++] = (cand_t){ s, t, score };
        }
    }
    if (use_hint_order && cands && total > 1) {
        qsort(cands, (size_t)total, sizeof(cand_t), cand_cmp);
    }

    /* ---------------- Checkpoint/Resume setup (only for -mp) ---------------- */
    extern const char *g_cp_path;
    extern int g_cp_interval_sec;
    uint32_t *done_words = NULL; /* bitset: 1 = candidate processed */
    size_t words = (size_t)((total + 31) / 32);
    if (words == 0) words = 1;
    done_words = (uint32_t*)calloc(words, sizeof(uint32_t));
    if (!done_words) { free(cands); return false; }

    int use_cp = (g_cp_path && *g_cp_path) ? 1 : 0;
    if (use_cp) {
        int hs = use_hint_order && ref ? ref->pos[1] : 0;
        int ht = use_hint_order && ref ? ref->pos[2] : 0;
        (void)cp_load_file(g_cp_path, n, target_length, total, hs, ht, use_hint_order, done_words, words);
        /* Create or refresh the checkpoint file immediately so users can see it early */
        (void)cp_save_file(g_cp_path, n, target_length, total, hs, ht, use_hint_order, done_words, words);
    }
    int interval = (g_cp_interval_sec > 0) ? g_cp_interval_sec : 60;
    struct timespec ts_last_flush; clock_gettime(CLOCK_MONOTONIC, &ts_last_flush);

    /* Parallelise across ordered candidate list using a task-based model */
#pragma omp parallel
    {
#pragma omp single
        {
#pragma omp taskgroup
            {
#pragma omp taskloop grainsize(1)
                for (long long i = 0; i < total; ++i)
                {
                    if (found)
                    {
                        continue;
                    }
                    /* skip already processed candidate if resuming */
                    if (use_cp)
                    {
                        size_t wi = (size_t)(i >> 5);
                        uint32_t mask = 1u << (i & 31);
                        if (done_words[wi] & mask)
                            continue;
                    }
                    int second = cands[i].s;
                    int third = cands[i].t;
                    /* local state per iteration */
                    uint64_t dist_bs[BS_WORDS] = {0};
                    int pos[MAX_MARKS];
                    pos[0] = 0;
                    pos[1] = second;
                    pos[2] = third;
                    set_bit(dist_bs, second);
                    int d13 = third;          /* third - 0 */
                    int d23 = third - second; /* third - second */
                    /* quick duplicate tests before committing */
                    if (test_bit(dist_bs, d13) || test_bit(dist_bs, d23))
                        continue;
                    set_bit(dist_bs, d13);
                    set_bit(dist_bs, d23);

                    if (dfs(3, n, target_length, pos, dist_bs, false))
                    {
                        int old_found;
#pragma omp atomic capture
                        {
                            old_found = found;
                            found = 1;
                        }
                        if (old_found == 0)
                        {
                            res_local.marks = n;
                            res_local.length = pos[n - 1];
                            memcpy(res_local.pos, pos, n * sizeof(int));
#pragma omp cancel taskgroup
                        }
                    }
                    /* mark candidate processed and possibly flush checkpoint */
                    if (use_cp)
                    {
                        size_t wi = (size_t)(i >> 5);
                        uint32_t mask = 1u << (i & 31);
                        __sync_fetch_and_or(&done_words[wi], mask);
                        struct timespec ts_now;
                        clock_gettime(CLOCK_MONOTONIC, &ts_now);
                        time_t dt = ts_now.tv_sec - ts_last_flush.tv_sec;
                        if (dt >= interval)
                        {
#pragma omp critical(cp_io)
                            {
                                /* re-check inside critical to avoid thundering herd */
                                struct timespec ts_chk;
                                clock_gettime(CLOCK_MONOTONIC, &ts_chk);
                                if (ts_chk.tv_sec - ts_last_flush.tv_sec >= interval)
                                {
                                    int hs2 = use_hint_order && ref ? ref->pos[1] : 0;
                                    int ht2 = use_hint_order && ref ? ref->pos[2] : 0;
                                    (void)cp_save_file(g_cp_path, n, target_length, total, hs2, ht2, use_hint_order, done_words, words);
                                    ts_last_flush = ts_chk;
                                }
                            }
                        }
                    }
                }
            } /* end taskgroup */
        }     /* end single */
    }         /* end parallel */
    if (use_cp) {
        int hs = use_hint_order && ref ? ref->pos[1] : 0;
        int ht = use_hint_order && ref ? ref->pos[2] : 0;
        (void)cp_save_file(g_cp_path, n, target_length, total, hs, ht, use_hint_order, done_words, words);
    }
    if (found)
    {
        *out = res_local;
        free(cands);
        free(done_words);
        return true;
    }
    free(cands);
    free(done_words);
    return false;
#else /* !_OPENMP */
    return solve_golomb(n, target_length, out, verbose);
#endif

}

/* ===========================================================================
 * DYNAMIC TASK SOLVER (-d)
 *
 * Uses OpenMP taskloop with cancellation for finer-grained load balancing.
 * Each (second, third) pair becomes an independent task. When one task finds
 * a solution, `omp cancel taskgroup` stops all remaining tasks.
 *
 * Trade-off: higher per-task overhead than -mp, but better load balancing
 * when subtree sizes vary significantly. Requires OMP_CANCELLATION=TRUE.
 * =========================================================================== */
bool solve_golomb_mt_dyn(int n, int target_length,
                         ruler_t *out, bool verbose)
{
#ifdef _OPENMP
    if (n > MAX_MARKS || target_length > MAX_LEN_BITSET)
        return false;
    init_avx512_flag();
    if (n <= 3)
        return solve_golomb(n, target_length, out, verbose);

    volatile int found = 0; /* shared flag  */
    ruler_t local;          /* winning ruler */

    const int half = target_length / 2;             /* symmetry break */
    const int T    = target_length - (n - 3);       /* tight bound for third */
    int second_max = half;
    if (second_max > T - 1) second_max = T - 1;
    if (second_max < 1) second_max = 1;

    /* Flatten (second, third) pair space so taskloop balances uniformly. */
    long long total = 0;
    for (int s = 1; s <= second_max; ++s) {
        int cnt = T - s;
        if (cnt > 0) total += cnt;
    }
    if (total <= 0) return false;

    cand_t *cands = (cand_t*)malloc((size_t)total * sizeof(cand_t));
    if (!cands) return false;
    {
        long long k = 0;
        for (int s = 1; s <= second_max; ++s)
            for (int t = s + 1; t <= T; ++t)
                cands[k++] = (cand_t){ s, t, 0 };
    }

#pragma omp parallel
    {
#pragma omp single
        {
#pragma omp taskgroup
            {
#pragma omp taskloop grainsize(64) firstprivate(n, target_length, verbose) shared(found, local, cands, total)
                for (long long i = 0; i < total; ++i)
                {
                    if (found) continue; /* early poll */

                    int second = cands[i].s;
                    int third  = cands[i].t;

                    int pos[MAX_MARKS];
                    uint64_t bs[BS_WORDS] = {0};
                    pos[0] = 0;
                    pos[1] = second;
                    pos[2] = third;
                    set_bit(bs, second);
                    int d13 = third;
                    int d23 = third - second;
                    if (d23 == second || test_bit(bs, d13) || test_bit(bs, d23))
                        continue;
                    set_bit(bs, d13);
                    set_bit(bs, d23);
                    if (dfs(3, n, target_length, pos, bs, verbose)) {
                        int old;
#pragma omp atomic capture
                        { old = found; found = 1; }
                        if (old == 0) {
                            local.marks = n;
                            local.length = pos[n - 1];
                            memcpy(local.pos, pos, n * sizeof(int));
                            /* stop remaining tasks */
#pragma omp cancel taskgroup
                        }
                    }
                }
            } /* taskgroup */
        } /* single */
    } /* parallel */

    free(cands);
    if (found)
    {
        *out = local;
        return true;
    }
    return false;
#else
    return solve_golomb(n, target_length, out, verbose);
#endif

}

