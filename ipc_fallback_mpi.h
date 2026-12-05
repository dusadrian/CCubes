/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_IPC_FALLBACK_MPI_H
#define CCUBES_IPC_FALLBACK_MPI_H

/* These calls belong to the discovery MPI command loop and its main thread. */
int ccubes_mpi_fallback_ranks(void);
void ccubes_mpi_fallback_start(void);
void ccubes_mpi_fallback_follow(void);

#endif
