// Adapted from output/audit-6533737/overlap129.c for configurable widths.
// Index every query start. Rolling hashes wrap modulo 2^64 and only select
// candidates. Full equality decides each match, including hash collisions.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MULT UINT64_C(11400714819323198485)
#define BUCKET(x) ((x) >> 42)

static uint64_t advance(uint64_t state, const uint16_t *tokens, int32_t i,
                        int32_t width, uint64_t power) {
    return state * MULT + tokens[i] - (i >= width ? power * tokens[i - width] : 0);
}

int scan(const uint16_t *train, int32_t n, const uint16_t *query, int32_t m,
         int32_t width, int32_t *result) {
    if (width <= 0 || n < 0 || m < 0) return 1;
    if (m == 0 || n < width || m < width) return 0;
    int32_t *index = calloc(1 << 22, sizeof(*index));
    int32_t *next = calloc((size_t)m, sizeof(*next));
    uint64_t *hash = calloc((size_t)m, sizeof(*hash));
    int status = 1;
    if (!index || !next || !hash) goto done;
    uint64_t power = 1, rolling = 0;
    for (int32_t k = 0; k < width; k++) power *= MULT;

    // Linked lists use one-based offsets, leaving zero as the empty link.
    for (int32_t i = 0; i < m; i++) {
        rolling = advance(rolling, query, i, width, power);
        int32_t start = i - width + 1;
        if (start < 0) continue;
        hash[start] = rolling;
        next[start] = index[BUCKET(rolling)];
        index[BUCKET(rolling)] = start + 1;
    }

    // Removing matched entries retains the first training offset for every
    // occurrence in the query, even when either side contains repetitions.
    rolling = 0;
    for (int32_t i = 0; i < n; i++) {
        rolling = advance(rolling, train, i, width, power);
        int32_t start = i - width + 1;
        if (start < 0) continue;
        int32_t *link = &index[BUCKET(rolling)];
        while (*link) {
            int32_t j = *link - 1;
            if (rolling == hash[j] &&
                !memcmp(train + start, query + j, sizeof(*train) * width)) {
                result[j] = start;
                *link = next[j];
            } else {
                link = &next[j];
            }
        }
    }
    status = 0;
done:
    free(index);
    free(next);
    free(hash);
    return status;
}
