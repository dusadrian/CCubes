/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_COVER_H
#define CCUBES_LUT_COVER_H
#ifdef __cplusplus
extern "C" {
#endif

/* Row-major binary care points, encoded as 1/2. On success the caller
 * owns the input-major solution (0 dash, 1 negative, 2 positive). */
typedef struct {
    int *on, *off;
    int positives, negatives;
    int *solution;
    int terms;
    /* Retained IPC chart, cube-major. Owned by the caller. */
    int *columns;
    int column_count;
    const unsigned char *polarity; /* Borrowed for a single optimized seed. */
} LutCover;

typedef struct {
    double ipc_wall, ipc_cpu, polish_wall, polish_cpu;
} LutTimes;

int lut_cover_team_size(void);
int lut_cover_solve(LutCover *problem, int width, LutTimes *times);

#ifdef __cplusplus
}
#endif
#endif
