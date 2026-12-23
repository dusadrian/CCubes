/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_IPC_DISCOVERY_MPI_H
#define CCUBES_IPC_DISCOVERY_MPI_H

#include <mpi.h>

/* All scalar search collectives belong to the current output team. Only
 * the command loop and transfers between team leaders use the entire job. */
MPI_Comm ccubes_mpi_team(void);
/* One scalar IPC invocation, with the entire communicator intact. */
void ccubes_mpi_lut_begin(int threads);
void ccubes_mpi_lut_end(void);
void ccubes_mpi_begin_outputs(int teams);
void ccubes_mpi_end_outputs(void);
void ccubes_mpi_receive_outputs(void);

#endif
