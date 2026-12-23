/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef JOINT_REDISTRIBUTE_H
#define JOINT_REDISTRIBUTE_H

#include <stdint.h>

typedef struct {
    /* Point rows are row-major. Solutions are input-major. */
    const int *on, *off, *solution;
    int positives, negatives, terms;
    int *replacement;
    int count;
} JointOutput;

typedef struct {
    int initial, products, passes;
    uint64_t initial_literals, literals, connections, peak_bytes;
} JointImprovement;

#ifdef __cplusplus
extern "C" {
#endif

/* The index owns the immutable care table. Its live bytes must be removed
 * from the shared budget before dividing the remainder among trials. */
typedef struct JointPoints JointPoints;
JointPoints *joint_points_create(const JointOutput *data, int width, int outputs,
                                 uint64_t bytes, double seconds, uint64_t *live);
int joint_save_checkpoint(const char *path, const JointOutput *data, int width,
                          int outputs, int next, uint64_t bytes);
int joint_load_checkpoint(const char *path, const JointPoints *points, JointOutput *data,
                          int *next, uint64_t bytes, JointImprovement *cost);
void joint_points_destroy(JointPoints *points);
enum JointMethod {
    JOINT_RELAX, JOINT_DELETE, JOINT_AGGRESSIVE, JOINT_LITERAL,
    JOINT_SHARED, JOINT_SPARSE, JOINT_CHAIN, JOINT_PERTURB,
    JOINT_METHODS, JOINT_MERGE = JOINT_METHODS
};
int joint_strategy_trial(const JointPoints *points, JointOutput *data, uint64_t bytes,
                         double seconds, int fast, uint32_t seed, int initial,
                         int method, JointImprovement *result);
int joint_trial(const JointPoints *points, JointOutput *data, uint64_t bytes,
                double seconds, int fast, uint32_t seed, int initial, JointImprovement *result);

int joint_redistribute(JointOutput *data, int width, int outputs, uint64_t bytes,
                       double seconds, int fast, JointImprovement *result);

/* A nonzero seed selects a relaxed, then a cost-neutral repair cycle. */
int joint_follow_up(JointOutput *data, int width, int outputs, uint64_t bytes,
                    double seconds, int fast, uint32_t seed, JointImprovement *result);

#ifdef __cplusplus
}
#endif
#endif
