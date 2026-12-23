# Configuration cleanup and migration

The public solver uses formal command-line arguments. The table below records the four former ordinary environment controls. Native IPC uses the same explicit configuration model.

## Runtime environment audit

| Former setting | Decision | Replacement |
| --- | --- | --- |
| `CCUBES_DETERMINISTIC` | Keep reproducible PI ordering; remove environment lookup. | `--deterministic` |
| `CCUBES_LOCK_STATS` | Keep useful contention profiling; pass enablement explicitly to the profiler. | `--lock-stats` |
| `CCUBES_TEST_PI_GENERATOR` | Retire forced-generator overrides. | Generator comparisons live in CCubesIPC. |
| `CCUBES_TEST_PROJECTION_RWLS` | Retire experimental RWLS activation. | The ordinary projection RWLS test build lives in CCubesIPC. |

CCubes reads its application settings from command-line arguments. OpenMP and Gurobi still read their own runtime settings, including the Gurobi license configuration.

The ordinary executable retains the existing automatic projection/MMCS policy, certified complete-prime enumeration, hybrid effort profiles, the one-cube shortcut, and automatic pool budgets. Removing an experimental override does not remove algorithms already used by the normal policy. Internal search budgets remain implementation constants; they have not been expanded into new public tuning options.

## Command-line migration

Long names are canonical in help, examples, and maintained integration tests. Values can follow a space or `=`. Names must match exactly; Boolean switches reject values. Short spellings remain compatibility aliases and produce one deprecation warning per invocation (`-h` remains a quiet help alias).

| Previous spelling | Preferred spelling |
| --- | --- |
| `-b64` | `--bits-per-word 64` |
| `-t8` | `--threads 8` |
| `-w0`, `-w1`, `-w2` | `--weights none`, `--weights complexity`, `--weights sharing` |
| `-s0`, `-s1` | `--solver hybrid`, `--solver gurobi` |
| `-e0`, `-e1`, `-e2` | `--effort 0`, `--effort 1`, `--effort 2` |
| `-d` | `--deterministic` |
| `-c` | `--certify` |
| `-p` | `--pool` |
| `--checkpoint-every=600` | `--checkpoint-every 600` (both forms remain valid) |
| `-r=run.chk` | `--resume run.chk` |
| `-i1=run.chk` | `--inspect run.chk --inspect-level 1` |
| `-dbg2=debug.log`, `-debug2=debug.log` | `--debug 2 --debug-file debug.log` |
| `-h` | `--help` |

`--threads 0` now consistently means automatic thread selection; previously explicitly passing `-t0` selected one thread while omission selected available cores. Other default algorithm choices are preserved. Former permissive `atoi()` parsing no longer accepts text such as `-sabc` as solver 0 or `-w1junk` as weight 1. Empty file paths and values are rejected. Combined legacy arguments are decoded without modifying `argv`.

The parser lives in `cli.c`/`cli.h`. One option registry supplies name matching, value requirements, and help descriptions. Parsing does not open files. `main.c` receives explicit settings, and the lock profiler receives an explicit Boolean. This keeps future configuration additions reviewable in one place.

The writer uses checkpoint version 11. The reader accepts versions 8 through 11. When resuming version 8, CCubes replays the interrupted generation level from task zero. Resume restores the saved word width, weights, solver, and pool settings. Supply invocation-specific controls again as needed. Ordinary runs fall back to the bundled hybrid solver when Gurobi is unavailable.

For the ordinary hybrid solver, effort 2 starts each smaller-cover search serially. For hard targets, one worker retains the original search order and node allowance while the others share a separate node allowance of the same size. Both allowances carry across successive targets within each profile. The team needs at least three workers and its size follows `--threads`, the remaining search budget, and worker scratch space. Equal-size pool enumeration runs separately. At debug level 1, `finish_nodes` and `finish_extra_nodes` report the work in the two allowances. `finish_workers` reports the largest team used and `finish_active_workers` counts workers that expanded a node or found a cover in a search. When multiple workers find valid covers, the first one accepted supplies the witness.

`--ipc-wall-time SECONDS` gives native multi-output binary IPC a shared elapsed target. It schedules varying outputs concurrently, then applies parallel joint rounds within the remaining time. Use a single process and set `--threads` to its CPU allocation. This is a soft target. Validation and emission can take additional time.

## Native IPC repair and parallel search

Standard and fast IPC divide default recovery work among workers. The
number of ranks leaves the per-output time allowance unchanged. In a discovery MPI build, native
multi-output searches divide ranks among independent nonconstant outputs.
Each team runs its own search. The coordinator restores output order
before joint finishing. Elapsed search time counts overlapping
work once. Single-output searches and calls with pool files or incumbent
callbacks retain one team for the entire allocation.

With native repair enabled, small residual components can also be solved by split-and-join. Standard native IPC enables repair by default. Use `--ipc-no-repair` to disable repair and its pricing weights. Fast IPC enables repair only when requested with `--ipc-repair`. Native repair keeps the verified candidate with the fewest cubes, breaking ties by its total input literals. A cube-count proof applies to the retained columns and frozen exterior of that repair. Proving the least possible literal count at that cube count is a separate optimization.

With an explicit `--ipc-terminal-reserve`, an output team with at least 32
effective four-worker groups on at least two hosts can also run repair
alongside pricing and search when repair is enabled.
One quarter of the groups try frozen-pool repairs from the common incumbent,
split between smaller neighborhoods suited to split-and-join and wider native
repairs. The search and pricing groups use the remaining workers. The coordinator
verifies the winning cover and compares cube count first and then total input
literals. Any proof from a repair applies to that repair’s frozen exterior and
pool. Automatic terminal repair uses the existing recovery deadline.

## Native IPC fallback work

The native master starts each solve with the effort preset (400,000 visits at effort 1). Use `--ipc-fallback-nodes N` to fix the total from 1 to 2,147,483,647. Warm search, calibration, local workers, MPI ranks and successive targets and profiles all spend from this same allowance.

With `--ipc-fallback-nodes auto` (the default), a single worker keeps the preset. On an eligible parallel target with at least 8,192 visits left, one worker first searches with 1/32 of the remaining allowance. A witness or exhaustive result takes effect immediately. An unfinished sample counts toward the cap, and the team starts from the root. When the team consumes the rest of the allowance, the coordinator compares its visits per elapsed second, including setup and communication, with the serial traversal on that target.

A measured gain of at least 25% allows the team to continue its current search. Its parallel node allowance scales by the square root of the measured speedup, up to eightfold. The coordinator checks elapsed time when granting more work and stops the extension after half the estimated time saving has been spent. These estimates depend on branch cost and scheduling. An interrupted search keeps the incumbent and leaves the smaller target open. The native polish log reports the effective cap, total visits and visits spent sampling.

## Systematic certification

Use `--certify-systematic` to request a proof and `--certification-time-limit SECONDS` to choose how long certification may run for each output after minimization. The shared deadline covers validation, pricing, search, and proof checking. Weighted certification can use all the time left after pricing. SAT runs if a gap, time, and work allowance all remain after weighted certification. With separate stage clocks, weighted search and checking default to 10 seconds and the SAT fallback defaults to 2 seconds per output.

`--checkpoint-after` and `--checkpoint-every` act during ordinary projection. A save-and-exit pauses minimization before certification begins. Reapply the certification options when resuming a checkpoint.

| Advanced options | Behavior |
| --- | --- |
| `--systematic-weighted-seconds`, `--systematic-native-sat-seconds` | Set individual stage times. Zero skips that stage. Setting both to zero runs initial validation and pricing only. |
| `--systematic-weighted-work` | Caps weighted stage work. Zero disables the cap. |
| `--systematic-verifier-seconds`, `--systematic-verifier-work` | Enable a separate checker budget and pause the weighted search clock while checking. The default checker time is one second when enabled. An explicit work limit of zero removes the checker-specific cap. Any combined work cap still applies. |
| `--systematic-certification-work` | Caps combined weighted and SAT work. Zero disables the cap. The weighted stage can use all remaining work, subject to any explicit weighted stage limit. |
| `--systematic-strengthening`, `--systematic-descent` | SAT profiles use `anchored-rows` by default. Other profiles are `none`, `groups`, `ordering`, and `combined`. Target descent uses `fresh` by default or `reuse`. |

The individual stage time and work limits require stage timing. The combined work cap and the experimental SAT controls can accompany either timing mode.

## IPC configuration

Ordinary solving remains the default. Use `--route ipc` to select the native solver or `--route auto` for automatic selection. The legacy route value `e0` means ordinary, and `--progressive-cover` selects IPC. IPC-only resource, pool, and finishing options require a run routed to IPC.

`--ipc-time-target` sets the soft search target per output. The terminal reserve comes out of the base target. Exact pricing extends the target. The optional global-bound stage has its own allowance. Literal polishing follows the search and uses the yield-based stopping rule. Use `--memory-mb` for the native memory budget and `--log-file` for either route. The [complete argument reference](README.md#complete-argument-reference) lists the supported controls. Older experiment settings remain documented with their original development revisions.

## Build and dependency settings retained

Build configuration remains in the Makefile: compiler selection (`CC`, `CXX`), build mode (`MODE`), CPU flags (`CPU_FLAGS`), sanitizers (`SAN`), backend selection (`DISABLE_OMP`, `USE_PTHREAD`), and Gurobi discovery/license paths (`GUROBI_HOME`, `GUROBI_LIC`, `GUROBI_LIB`, `GUROBI_LIBNAME`, `GRB_LICENSE_FILE`). These configure compilation or an external dependency and are not hidden minimization experiments. They should remain build/dependency settings rather than executable arguments.

The remaining interface migration step is to update external scripts that use deprecated short options before deciding when to remove those aliases. Ignored historical experiments may still contain old names; they need explicit migration if reused.
