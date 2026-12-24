/* Loader for the choose table (see include/choose.h). */
#define _POSIX_C_SOURCE 200809L
#include "choose.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint8_t g_table[CHOOSE_BYTES];
static int g_ready = 0;

static int load_file(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    choose_header_t h;
    int ok = fread(&h, sizeof h, 1, fp) == 1 &&
             memcmp(h.magic, "GCHOOSE1", 8) == 0 &&
             h.bits == CHOOSE_BITS && h.max_m == CHOOSE_MAX_M &&
             fread(g_table, 1, CHOOSE_BYTES, fp) == CHOOSE_BYTES &&
             choose_fnv1a(g_table, CHOOSE_BYTES) == h.fnv1a;
    fclose(fp);
    if (!ok) {
        fprintf(stderr, "[choose] %s is invalid, ignored\n", path);
        memset(g_table, 0, sizeof g_table);
    }
    return ok;
}

const uint8_t *choose_table(void)
{
    if (g_ready) return g_table;
    g_ready = 1;
    if (getenv("GOLOMB_NO_CHOOSE")) return g_table;

    const char *env = getenv("GOLOMB_CHOOSE_FILE");
    if (env && *env) {
        if (!load_file(env)) fprintf(stderr, "[choose] cannot use %s\n", env);
        return g_table;
    }
    /* bin/golomb, nvidia/golomb_nv and test/bin/... all sit below the root */
    char exe[2048];
    const ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (len > 0) {
        exe[len] = '\0';
        for (int up = 0; up < 3; ++up) {
            char *slash = strrchr(exe, '/');
            if (!slash) break;
            *slash = '\0';
            char path[2200];
            snprintf(path, sizeof path, "%s/data/choose16.bin", exe);
            if (load_file(path)) return g_table;
        }
    }
    if (load_file("data/choose16.bin")) return g_table;
    fprintf(stderr, "[choose] data/choose16.bin not found (run `make choose`); using OGR bounds only\n");
    return g_table;
}
