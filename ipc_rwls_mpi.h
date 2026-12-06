/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_IPC_RWLS_MPI_H
#define CCUBES_IPC_RWLS_MPI_H

int ccubes_mpi_rwls_ranks(void);
void ccubes_mpi_rwls_start(void);
int ccubes_mpi_portfolio_capacity(void);
int ccubes_mpi_portfolio_hosts(void);
int ccubes_mpi_portfolio_host_leader(void);
int ccubes_mpi_portfolio_threads(void);
void ccubes_mpi_rwls_follow(void);

#endif
