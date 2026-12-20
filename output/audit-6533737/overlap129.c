// Inputs are native uint16 arrays. The caller checks int32 lengths.
// Hash arithmetic is unsigned, modulo 2^64. Hash matches are only
// candidates. Compare all 129 tokens before recording or removing a query.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define N (1<<22)
#define MULT 11400714819323198485ULL
#define KEY(a) ((uint32_t)((a)>>42))
#define W 129

static uint64_t advance(uint64_t state, uint16_t *tokens, int i, uint64_t power) {
    return state*MULT + tokens[i] - (i>=W ? power* tokens[i-W] : 0);
}

int scan(uint16_t *train, int n, uint16_t *query, int m, int *result) {
    int *index=calloc(N, sizeof(int)), *prev=calloc(m, sizeof(int));
    uint64_t *hash=calloc(m, sizeof(uint64_t));
    int status=1;
    if (!index || !prev || !hash) goto done;
    uint64_t power=1, rolling=0;
    for (int k=0; k<W; k++) power*=MULT;

    // Index every query window by its ending offset (>=128, so 0 is free).
    for (int i=0; i<m; i++) {
        rolling=advance(rolling,query,i,power);
        if (i<W-1) continue;
        hash[i]=rolling;
        prev[i]=index[KEY(rolling)];
        index[KEY(rolling)]=i;
    }

    // One training pass. Retain the earliest match for each query, including
    // repeated query windows. The caller discards cross-row query windows.
    rolling=0;
    for (int i=0; i<n; i++) {
        rolling=advance(rolling,train,i,power);
        if (i<W-1) continue;
        int *ptr=index+KEY(rolling);
        while (*ptr) {
            int j=*ptr;
            if (rolling==hash[j] && !memcmp(train+i-W+1,query+j-W+1,sizeof(uint16_t)*W)) {
                result[j-W+1]=i-W+1;
                *ptr=prev[j];
            } else {
                ptr=prev+j;
            }
        }
    }
    status=0;
done:
    free(index);
    free(prev);
    free(hash);
    return status;
}
