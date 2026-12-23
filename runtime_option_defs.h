/*
    Copyright (c) 2016–2026, Adrian Dusa
    All rights reserved.

    License: Academic Non-Commercial License (see LICENSE file for details).
    SPDX-License-Identifier: LicenseRef-ANCL-AdrianDusa
*/

/* Included repeatedly with PUBLIC_OPTION defined. */
PUBLIC_OPTION(PROGRESSIVE_WALL_TIME, "ipc-wall-time", NUMBER, 0, 86400000, NULL, "Shared elapsed target in seconds for native multi-output binary IPC, including joint search. 0 disables")
PUBLIC_OPTION(PROGRESSIVE_PORTFOLIO, "ipc-portfolio", INTEGER, 0, 1, NULL, "Use adaptive joint strategies and recombine verified covers (default 0)")
PUBLIC_OPTION(PROGRESSIVE_STALL_ROUNDS, "ipc-stall-rounds", INTEGER, 1, INT_MAX, NULL, "Stop joint search after this many consecutive rounds without improvement (default 3)")
PUBLIC_OPTION(PROGRESSIVE_CHECKPOINT_ROUNDS, "ipc-checkpoint-rounds", INTEGER, 1, INT_MAX, NULL, "Keep a separate best PLA every N completed joint follow-up rounds")
PUBLIC_OPTION(PROGRESSIVE_RESUME, "ipc-resume", PATH, 0, 0, NULL, "Validate this joint checkpoint against the original PLA and continue from its best cover")
PUBLIC_OPTION(PROGRESSIVE_SEED_SECONDS, "ipc-seed-seconds", NUMBER, 0, 86400000, NULL, "Optional upper target for the scalar part of --ipc-wall-time in seconds")
PUBLIC_OPTION(PROGRESSIVE_TIME_LIMIT_SECONDS, "ipc-time-target", NUMBER, 0, DBL_MAX, NULL, "Soft IPC search time per output in seconds. Dedicated pricing and finishing can add time. 0 disables the target")
PUBLIC_OPTION(PROGRESSIVE_TERMINAL_RESERVE_SECONDS, "ipc-terminal-reserve", NUMBER, 0, DBL_MAX, NULL, "Seconds reserved within --ipc-time-target for final native IPC local search. 0 disables")
PUBLIC_OPTION(PROGRESSIVE_TERMINAL_PATIENCE_SECONDS, "ipc-terminal-patience", NUMBER, 0, DBL_MAX, NULL, "End the terminal reserve after this many seconds without a smaller cover; 0 spends the whole reserve")
PUBLIC_OPTION(PROGRESSIVE_EXACT_PRICING, "ipc-exact-pricing", INTEGER, 0, 1, NULL, "Native IPC exact pricing and node re-pricing have dedicated time outside the search target. 1 (default) or 0")
PUBLIC_OPTION(PROGRESSIVE_GLOBAL_BOUND_SECONDS, "global-bound-time-limit", NUMBER, 0, DBL_MAX, NULL, "Separate native IPC post-search global-bound allowance in seconds. 0 skips it")
PUBLIC_OPTION(PROGRESSIVE_MASTER, "ipc-master", CHOICE, 0, 0, "native", "IPC restricted-master backend: native")
PUBLIC_OPTION(PROGRESSIVE_MEMORY_MB, "memory-mb", INTEGER, 1, INT_MAX, NULL, "IPC process memory envelope in MiB")
PUBLIC_OPTION(PROGRESSIVE_NATIVE_EFFORT, "ipc-effort", INTEGER, 0, 2, NULL, "Native IPC effort: 0, 1, or 2")
PUBLIC_OPTION(PROGRESSIVE_FALLBACK_NODES, "ipc-fallback-nodes", AUTO_INTEGER, 1, INT_MAX, NULL, "Shared native IPC bounded-finish node cap. Use auto (default) to scale with measured fallback throughput, or a positive integer for a fixed cap")
PUBLIC_OPTION(PROGRESSIVE_PROFILE, "profile-pricing", INTEGER, 0, 1, NULL, "IPC pricing telemetry: 0 or 1")
PUBLIC_OPTION(PROGRESSIVE_COLUMN_POOL_IN, "load-pool", PATH, 0, 0, NULL, "Load a validated single-output IPC pool")
PUBLIC_OPTION(PROGRESSIVE_COLUMN_POOL_OUT, "save-pool", PATH, 0, 0, NULL, "Save the validated single-output IPC pool")
