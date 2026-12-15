/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE.
 * Included by progressive_cover.c for the discovery MPI build. */
#ifndef CCUBES_IPC_OUTPUT_TASKS_H
#define CCUBES_IPC_OUTPUT_TASKS_H

#include "ipc_discovery_mpi.h"
#include "ipc_rwls_mpi.h"
#include "runtime_options.h"

enum { OUTPUT_JOB = 1, OUTPUT_REPLY, OUTPUT_ROWS };

typedef struct {
    int index, inputs, on, off;
} OutputJob;

typedef struct {
    int index;
    ProgressiveCoverStatus status;
    int literal_terms, short_terms, joint_terms, exchange_terms;
} OutputReply;

/* No pointer values cross processes. Leaders exchange only the scalar prefix
 * of the result and each owned matrix, including alternatives for sharing. */
static void transfer_matrix(int **matrix, int count, int inputs, int peer, bool send) {
    if (!count) return;
    if (count < 0 || inputs <= 0 || (send && !*matrix) || (size_t)count > SIZE_MAX / sizeof(int) / inputs)
        MPI_Abort(MPI_COMM_WORLD, 1);
    size_t cells = (size_t)count * inputs;
    if (!send) {
        *matrix = malloc(cells * sizeof(int));
        if (!*matrix) MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (size_t offset = 0; offset < cells;) {
        int chunk = cells - offset > INT_MAX ? INT_MAX : (int)(cells - offset);
        if (send)
            MPI_Send(*matrix + offset, chunk, MPI_INT, peer, OUTPUT_ROWS, MPI_COMM_WORLD);
        else
            MPI_Recv(*matrix + offset, chunk, MPI_INT, peer, OUTPUT_ROWS, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
        offset += chunk;
    }
}

static void transfer_cover(ProgressiveCoverResult *result, const OutputReply *reply,
                           int inputs, int peer, bool send) {
    const int bytes = offsetof(ProgressiveCoverResult, solution);
    if (send)
        MPI_Send(result, bytes, MPI_BYTE, peer, OUTPUT_REPLY, MPI_COMM_WORLD);
    else
        MPI_Recv(result, bytes, MPI_BYTE, peer, OUTPUT_REPLY, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (!result->incumbent_valid) return;
    result->joint_candidate_count = reply->joint_terms;
    result->exchange_terms = reply->exchange_terms;
    transfer_matrix(&result->solution, result->cardinality, inputs, peer, send);
    transfer_matrix(&result->literal_candidate, reply->literal_terms, inputs, peer, send);
    transfer_matrix(&result->short_literal_candidate, reply->short_terms, inputs, peer, send);
    transfer_matrix(&result->joint_candidates, reply->joint_terms, inputs, peer, send);
    transfer_matrix(&result->exchange_candidate, reply->exchange_terms, inputs, peer, send);
}

/* The only scalar runtime override outside ProgressiveCoverOptions is the
 * shared fallback visit cap. Send its parsed value to the other leaders. */
static void output_settings(ProgressiveCoverOptions *options, int peer) {
    if (peer) {
        const char *value = ccubes_option(OPTION_PROGRESSIVE_FALLBACK_NODES);
        int visits = value ? (int)strtol(value, NULL, 10) : 0;
        MPI_Send(options, sizeof(*options), MPI_BYTE, peer, OUTPUT_JOB, MPI_COMM_WORLD);
        MPI_Send(&visits, 1, MPI_INT, peer, OUTPUT_JOB, MPI_COMM_WORLD);
    } else {
        int visits;
        MPI_Recv(options, sizeof(*options), MPI_BYTE, 0, OUTPUT_JOB, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&visits, 1, MPI_INT, 0, OUTPUT_JOB, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        ccubes_set_thread_count(options->requested_threads);
        ccubes_options_reset();
        if (visits) {
            static char value[32];
            snprintf(value, sizeof(value), "%d", visits);
            char *argv[] = {"--ipc-fallback-nodes", value};
            int index = 0;
            if (ccubes_options_parse(2, argv, &index, stderr) != 1) MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
}

void ccubes_mpi_receive_outputs(void) {
    ProgressiveCoverOptions options;
    output_settings(&options, 0);
    for (;;) {
        OutputJob job;
        MPI_Recv(&job, sizeof(job), MPI_BYTE, 0, OUTPUT_JOB, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (job.index < 0) break;
        PIstorage pi = {.inputs = job.inputs, .outputs = 1,
                        .ON_minterms = job.on, .OFF_minterms = job.off};
        transfer_matrix(&pi.ON_set, job.on, job.inputs, 0, false);
        transfer_matrix(&pi.OFF_set, job.off, job.inputs, 0, false);
        ProgressiveCoverResult result;
        ProgressiveCoverStatus status =
            progressive_cover_run_with_options(&pi, job.inputs, &options, &result);
        free(pi.ON_set);
        free(pi.OFF_set);
        OutputReply reply = {
            .index = job.index, .status = status,
            .literal_terms = result.literal_candidate ? result.cardinality : 0,
            .short_terms = result.short_literal_candidate ? result.cardinality : 0,
            .joint_terms = result.joint_candidate_count,
            .exchange_terms = result.exchange_candidate ? result.exchange_terms : 0
        };
        MPI_Send(&reply, sizeof(reply), MPI_BYTE, 0, OUTPUT_REPLY, MPI_COMM_WORLD);
        transfer_cover(&result, &reply, job.inputs, 0, true);
        progressive_cover_result_destroy(&result);
    }
}

static int compare_output_jobs(const void *lhs, const void *rhs) {
    const OutputJob *a = lhs, *b = rhs;
    /* Start expensive anchor searches first. Break ties by PLA order. */
    int64_t x = (int64_t)a->on * a->off, y = (int64_t)b->on * b->off;
    if (x != y) return x > y ? -1 : 1;
    return a->index - b->index;
}

static bool output_has_work(const PIstorage *pi) {
    return pi->ON_minterms > 0 && pi->OFF_minterms > 0 && pi->ON_set && pi->OFF_set;
}

static void assign_output(const PIstorage *outputs, OutputJob job, int leader, int count) {
    if (job.index >= 0) log_output_start(job.index, count);
    MPI_Send(&job, sizeof(job), MPI_BYTE, leader, OUTPUT_JOB, MPI_COMM_WORLD);
    if (job.index < 0) return;
    int *on = outputs[job.index].ON_set, *off = outputs[job.index].OFF_set;
    transfer_matrix(&on, job.on, job.inputs, leader, true);
    transfer_matrix(&off, job.off, job.inputs, leader, true);
}

/* Each leader owns at most one live scalar chart. Rank zero also solves
 * outputs, draining completed replies between its own searches. */
static ProgressiveCoverStatus *schedule_outputs(const PIstorage *outputs, int inputs, int count,
        const ProgressiveCoverOptions *options, ProgressiveCoverResult *results) {
    int ranks = ccubes_mpi_rwls_ranks();
    if (ranks < 2 || count < 2 || options->master_backend != PROGRESSIVE_MASTER_NATIVE ||
        options->column_pool_input_path || options->column_pool_output_path ||
        options->column_pool_snapshots || options->incumbent_callback || options->incumbent_callback_data)
        return NULL;

    OutputJob *jobs = calloc(count, sizeof(*jobs));
    if (!jobs) return NULL;
    int active = 0;
    for (int i = 0; i < count; ++i) {
        const PIstorage *pi = &outputs[i];
        if (output_has_work(pi))
            jobs[active++] = (OutputJob){i, inputs, pi->ON_minterms, pi->OFF_minterms};
    }
    ProgressiveCoverStatus *statuses = active > 1 ? calloc(count, sizeof(*statuses)) : NULL;
    if (!statuses) {
        free(jobs);
        return NULL;
    }
    qsort(jobs, active, sizeof(*jobs), compare_output_jobs);
    int teams = active < ranks ? active : ranks;
    fprintf(stderr, "CCUBES_MPI_OUTPUTS ranks=%d teams=%d nonconstant=%d outputs=%d\n",
            ranks, teams, active, count);
    ccubes_mpi_begin_outputs(teams);
    ProgressiveCoverOptions settings = *options;
    /* If the queue is longer than the allocation, keep the coordinator
     * responsive by having it take shorter jobs from the opposite end. */
    int next = active > teams ? 0 : 1;
    int local = active > teams ? jobs[--active].index : jobs[0].index;
    for (int leader = 1; leader < teams; ++leader) {
        output_settings(&settings, leader);
        assign_output(outputs, jobs[next++], leader, count);
    }

    int busy = teams - 1;
    while (local >= 0 || busy) {
        if (local >= 0) {
            log_output_start(local, count);
            statuses[local] = progressive_cover_run_with_options(&outputs[local], inputs, options,
                                                                 &results[local]);
            fprintf(stderr, "CCUBES_MPI_OUTPUT output=%d leader=0 ranks=%d seconds=%.6f\n",
                    local + 1, ccubes_mpi_rwls_ranks(), results[local].elapsed_seconds);
            local = -1;
        }
        while (busy) {
            if (next < active) {
                int ready;
                MPI_Iprobe(MPI_ANY_SOURCE, OUTPUT_REPLY, MPI_COMM_WORLD, &ready, MPI_STATUS_IGNORE);
                if (!ready) break;
            }
            OutputReply reply;
            MPI_Status source;
            MPI_Recv(&reply, sizeof(reply), MPI_BYTE, MPI_ANY_SOURCE, OUTPUT_REPLY, MPI_COMM_WORLD, &source);
            int leader = source.MPI_SOURCE;
            statuses[reply.index] = reply.status;
            transfer_cover(&results[reply.index], &reply, inputs, leader, false);
            fprintf(stderr, "CCUBES_MPI_OUTPUT output=%d leader=%d ranks=%d seconds=%.6f\n",
                    reply.index + 1, leader, 1 + (ranks - leader - 1) / teams,
                    results[reply.index].elapsed_seconds);
            if (next < active) {
                assign_output(outputs, jobs[next++], leader, count);
            } else {
                assign_output(outputs, (OutputJob){.index = -1}, leader, count);
                --busy;
            }
        }
        if (next < active) local = jobs[--active].index;
    }
    ccubes_mpi_end_outputs();
    free(jobs);
    return statuses;
}

#endif
