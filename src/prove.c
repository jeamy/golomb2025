/* Optimality proof driver, see include/prove.h. */
#define _POSIX_C_SOURCE 200809L
#include "prove.h"

#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

/* Reads the progress file.  Returns the next length to search, or -1 if the
 * file exists but does not belong to this proof or is damaged. */
static int load_progress(const char *path, int n, int first)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return first;
    char line[128];
    int fn = 0, ff = 0, next = first;
    bool ok = fgets(line, sizeof line, fp) &&
              sscanf(line, "GOLOMB-PROOF n=%d first=%d", &fn, &ff) == 2 && fn == n && ff == first;
    while (ok && fgets(line, sizeof line, fp)) {
        int L = 0, used = 0;
        double sec;
        /* no newline: the write was cut off, appending would garble the file */
        if (!strchr(line, '\n')) { ok = false; break; }
        if (sscanf(line, "L=%d excluded seconds=%lf%n", &L, &sec, &used) != 2 || L != next) ok = false;
        else ++next;
    }
    fclose(fp);
    return ok ? next : -1;
}

bool prove_optimal(int n, const char *progress, prove_search_fn search,
                   ruler_t *out, prove_info_t *info)
{
    memset(info, 0, sizeof *info);
    if (n < 3 || n > MAX_MARKS) {
        fprintf(stderr, "[PROVE] needs 3 <= n <= %d\n", MAX_MARKS);
        return false;
    }
    /* Dropping the last mark leaves an (n-1)-mark ruler. */
    const ruler_t *sub = lut_lookup_by_marks(n - 1);
    int first = n * (n - 1) / 2;
    if (sub && sub->length + 1 > first) first = sub->length + 1;

    ruler_t upper = {0};
    const bool have_upper = construct_golomb(n, &upper);
    const int limit = have_upper ? upper.length : MAX_LEN_BITSET + 1;
    if (have_upper)
        fprintf(stderr, "[PROVE] n=%d: constructed ruler of length %d; lengths %d..%d must be excluded.\n",
                n, limit, first, limit - 1);
    else
        fprintf(stderr, "[PROVE] n=%d: no construction; searching upwards from length %d.\n", n, first);
    fprintf(stderr, "[PROVE] Pruning relies on the known optimal lengths for fewer than %d marks.\n", n);

    int next = first;
    FILE *log = NULL;
    if (progress && *progress) {
        next = load_progress(progress, n, first);
        if (next < 0) {
            fprintf(stderr, "[PROVE] %s is damaged or belongs to another proof; remove it or use another file.\n", progress);
            return false;
        }
        const bool fresh = access(progress, F_OK) != 0;
        log = fopen(progress, "a");
        if (!log) { perror(progress); return false; }
        if (fresh) fprintf(log, "GOLOMB-PROOF n=%d first=%d\n", n, first);
        fflush(log);
        if (next > first)
            fprintf(stderr, "[PROVE] Resuming at length %d.\n", next);
    }
    info->first = first;
    info->resumed = next - first;

    bool ok = false;
    int L = next;
    for (; L < limit && L <= MAX_LEN_BITSET; ++L) {
        const double t0 = now_sec();
        ruler_t r = {0};
        const int rc = search(n, L, &r);
        const double dt = now_sec() - t0;
        if (rc < 0) {
            fprintf(stderr, "[PROVE] search failed at L=%d; no proof.\n", L);
            goto done;
        }
        if (rc > 0) {
            if (r.marks != n || r.length != L || !is_golomb_ruler(&r)) {
                fprintf(stderr, "[PROVE] invalid ruler reported at L=%d; no proof.\n", L);
                goto done;
            }
            fprintf(stderr, "[PROVE] L=%d: ruler found (%.3f s)\n", L, dt);
            *out = r;
            ok = true;
            break;
        }
        fprintf(stderr, "[PROVE] L=%d: excluded (%.3f s)\n", L, dt);
        if (log && (fprintf(log, "L=%d excluded seconds=%.3f\n", L, dt) < 0 || fflush(log) != 0))
            perror(progress);
    }
    if (!ok && have_upper && L >= limit) {
        *out = upper;
        info->from_construction = true;
        ok = true;
    }
    info->last = (ok ? out->length : L) - 1;
done:
    if (log) fclose(log);
    return ok;
}
