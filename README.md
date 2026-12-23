# CCubes

## Ordinary solver

CCubes is a Boolean minimizer designed to efficiently minimize functions with multiple outputs. It reads and writes PLA files. The ordinary solver is the default. Choose native incremental prime cover (IPC) explicitly with `--route ipc`, or use `--route auto` to select a route from the input and the requested options.

The minimization process is extremely efficient with incompletely specified functions with many don't cares. It compares the ON set minterms with the OFF set minterms, and for this reasons it needs a ".type fr" PLA file.

It employs a bottom-up search strategy, starting from the simplest combinations of 1 input, 2 inputs etc. and gradually increases the complexity. After each such level, it solves the minterm matrix and evaluates whether deeper prime implicants can still change the result.

For binary point inputs, ordinary automatic generation starts with a one-cube shortcut. It finds the conditions shared by all ON rows, checks the resulting cube against OFF, and drops redundant literals to obtain a prime. Each output solved this way skips PI generation. Each remaining output normally stops when another complete literal level leaves the cover size unchanged.

At a plateau with K products on binary point rows, classical CCubes checks whether K−2 columns from the current chart leave ON rows that one product could cover. The positions common to those rows must together exclude every OFF row. The check only decides whether to continue. CCubes generates the next complete literal level and solves the expanded chart, then checks again. `CCUBES_PLATEAU_CONTINUE` reports the current level and an upper bound on the width needed for the extra product.

The check allows 131,072 estimated work units per output and level. On small charts it ignores duplicate and dominated coverage only for this check and examines combinations of the remaining columns. When the combinations exceed the allowance, it checks pairs removed from the selected cover until the allowance runs out. All rows that lose coverage count, including rows covered by both removed products. The extra levels must fit both 65,536 candidate supports and 8,388,608 estimated operations per output, summed as supports × level × care rows from the first plateau. Elapsed time depends on the instance and hardware.

When all active outputs are continuing, automatic generation can try bounded MMCS even on small levels, using the projection cost estimate without a minimum node allowance. An unfinished trial falls back to full projection. This stopping rule remains heuristic. A smaller cover may need several new products together, or a useful level may exceed the limits. Input-dash patterns, certification, SAT overlap and IPC retain their existing stopping rules.

The ordinary solver accepts input-dash PLA pattern rows through a separate, explicitly announced heuristic path, with direct handling of constant outputs. That path uses the first plateau. Complete-prime certification requires binary point rows.

With `--route ipc`, a dash in a PLA input matches both binary values. IPC keeps one row per distinct source pattern. For a dashed output it builds prime cubes from ON patterns, excludes every cube that intersects an OFF pattern and uses the restricted cover master to select cubes. A selected cube must contain a whole ON pattern to receive credit for it. After chart selection, IPC tests each cube for deletion against the union of the remaining cubes on the original ON patterns. It splits a region only as needed and never materializes the binary truth table. Every retained cube has a private ON assignment. IPC then forms pairwise consensus cubes and drops literals while checking the original OFF patterns. A bounded native selector can replace earlier choices across this enlarged pool. It adds individual ON witnesses when a proposal misses part of a source pattern and verifies a proposed improvement on every ON pattern before accepting it. It keeps the irredundant incumbent if the search reaches its budget. The point-input global pricing bound is unavailable on this path. Saved symbolic pools use the ordered source patterns as their identity and retain a chart-feasible warm start. On resume IPC repeats the finishing pass before publishing the cover. Automatic routing keeps dashed inputs on the ordinary heuristic path.

For binary point inputs, the ordinary solver also tries to reduce input literals at the selected cube counts. This runs after any pooling, certification and joint selection. Each replacement must still cover the ON points and avoid the OFF points. The search uses the same limit as native IPC of 200,000 nodes per cube per pass. It skips one-cube outputs when every position shared by the ON points is required. For multiple outputs the solver accepts a batch only if it reduces distinct products or keeps their count and reduces input literals. If a batch fails this check, the solver retries with the outputs that leave shared products intact. `CCUBES_ORDINARY_LITERAL_POLISH` reports scalar literal counts for the outputs examined, counting a shared term once for each output that uses it. Cube-count certificates remain valid. The literal search is bounded and does not certify a literal minimum.

On binary point inputs, both routes then try replacing two cubes together at the same per-output cube count. Each pair must cover the ON points that would be lost by removing both cubes. The solver splits up to 12 such points into two nonempty groups and searches for a short legal cube for each group. It keeps the largest verified saving found in each of up to four passes. Multi-output replacements must improve the merged PLA under the joint objective.

This search is heuristic. Per output, 200,000 work units cover pair scans, group fits and support search nodes across all passes. The allowance decreases with input width and the number of packed care words. The solver skips pair search above four million input cells across the ON and OFF rows or when scratch space is insufficient. `CCUBES_PAIR_LITERAL_POLISH` reports the scalar literal counts before and after acceptance, the number of pairs examined, provisional replacements and outputs that reached their work limit. A cube-count certificate does not prove literal minimality.

For binary point inputs, both ordinary and IPC runs finish multi-output minimization by searching for fewer distinct products across outputs. IPC also performs this pass on dashed inputs. After scalar selection (including any ordinary pooling), the solver checks which products can drive other outputs, tries intersections of compatible products and expands them against both OFF sets. It checks coverage on the original care rows, adding witnesses for missed ON regions as needed.

The joint objective minimizes distinct products first, then input literals counted once per product, then output connections. An individual output may use more cubes when that improves the merged PLA. Runs with `--certify`, `--certify-systematic` or systematic SAT overlap keep every scalar count unchanged. These scalar proofs do not establish a joint minimum. The joint pass is heuristic and keeps the best verified cover within its work and memory budgets and a soft limit of ten additional seconds (shortened by a smaller IPC time target). `CCUBES_ORDINARY_JOINT` and `CCUBES_IPC_JOINT` compare the merged scalar solution with the final product and input literal counts. The final PLA and `CCUBES_COVER_RESULT` reflect the selected cover.

### Joint refinement and independent outputs

The default is multi-output minimization. Use `--single-output` on either route to optimize each output independently. Each emitted product then drives exactly one output. Identical input patterns on different outputs appear on separate lines and count separately in `.p`. This option is incompatible with `--pool` and `--weights sharing`.

On binary point inputs, both routes also try redistributing the ON points that depend on a product among up to ten other products. Each recipient can change its literals while retaining the points that still depend on it. The search may instead shorten the original product after a partial transfer. It removes redundant connections, checks every specified output bit and installs only a strict improvement under the joint objective. `CCUBES_JOINT_REDISTRIBUTION` reports accepted changes.

The solver builds the point table, literal columns and OFF index once per redistribution. Each trial has private coverage counters, temporary masks and candidate products. The shared index is charged once against the memory budget before the solver divides the remainder among trials. `CCUBES_JOINT_POINTS` reports the index size, setup time and number of opening trials.

By default the solver follows the initial redistribution with parallel rounds. Each trial starts from the same accepted cover and checks the original care points. A follow-up trial may spend up to two additional literals on a partial transfer during its first phase. Its second phase requires partial transfers to maintain or reduce literal cost. Both phases include literal polishing.

Every second round, one trial restarts the initial polishing and deletion search from the current best cover. Other trials continue exploring different transfer orders. The solver skips a repeated deterministic restart if the cover has stayed unchanged since the previous restart. With `--threads 1`, a restart occupies the entire round. Thread count, product count and memory limit concurrency.

For native multi-output binary point IPC with up to 1,024 inputs and outputs, the default joint search has no elapsed limit. The initial scalar searches and opening trials can run concurrently within each stage. Each round starts all workers from the current best cover. A strict improvement in products, then input literals, then connections resets the stall count. Three consecutive unsuccessful rounds end the search by default. Set `--ipc-stall-rounds N` to change that threshold. An optional `--ipc-wall-time` stops the search sooner if its deadline arrives. Stagnation does not prove optimality. `CCUBES_JOINT_ROUND` reports the worker count, the winning trial, the restart trial and the number of consecutive unsuccessful rounds. Trial indices start at zero. A value of `-1` means no winner or no restart, respectively.

For a shared elapsed target use `./ccubes --route ipc --threads 32 --ipc-wall-time 300 source.pla result.pla`. This optional mode uses one process for native multi-output binary points. It reserves up to four seconds for final checks and output and targets one eighth of the remaining search time for concurrent scalar searches. The initial redistribution has a target of one sixth of the time left after preparing the care table. Trial zero runs the original polishing and deletion strategy. Other opening trials start with polishing and use different orders for relaxed transfers. The best verified cover seeds the parallel follow-up rounds until the shared deadline or the stall limit. It uses timed local search and omits dedicated exact pricing and secondary starts. It cannot be combined with separate per-output time targets, global bounds or independent output mode. Input preparation, completing an in-progress solver operation, validation and writing the PLA can exceed a short target. Use an external timer when a hard cutoff is required.

Ordinary redistribution retains its 90-second soft limit. Fast IPC keeps its three-second redistribution target unless a shared deadline applies. The initial search and each restart run up to 16 passes each. Follow-up trials run up to three passes in the first phase and six in the second. Fast mode limits each phase and each initial or restarted search to one pass. Validation and publication can add time. Certified runs that preserve scalar counts, symbolic inputs and problems exceeding 1,024 inputs or outputs keep their existing finishing steps. Exhausting scratch memory leaves the prior cover intact.

### Optional joint portfolio

Add `--ipc-portfolio 1` to a regular native multi-output point IPC run. Without the switch the existing search is unchanged.

The eight slot counts in `CCUBES_JOINT_PORTFOLIO` correspond in order to relaxed transfer, deletion, aggressive transfer, equal-cost literal replacement, high sharing first, low sharing first, longer transfer chains and randomized perturbation followed by repair. With 64 trials the first allocation is eight each. The coordinator discounts previous attempts and wins by a factor of 0.75 per round. Extra slots favor high win rates with smoothing. The regular deterministic restart still takes the final slot when due.

After choosing the best improving trial, the coordinator tries combining it with the best other improving candidate from each method, subject to time and memory. It pools the geometries, drops redundant products and attachments, validates against the original care points and accepts only strict improvements over the current winner. `CCUBES_JOINT_MERGE` reports the winning method, combinations tried and improvements. A contributing donor earns half credit. Allocation history resets on resume.

### Automatic joint checkpoints

A regular native multi-output point run saves the seed and each completed round in `DEST.checkpoint.pla`. One coordinator publishes a complete best cover by replacing a sibling temporary file atomically. `--ipc-checkpoint-rounds 5` also saves `DEST.round-000005.pla`, `DEST.round-000010.pla` and subsequent multiples of five, even when the best cover is unchanged. The opening is round zero. Use a separate destination for each experiment.

```sh
./ccubes --route ipc --threads 64 --ipc-checkpoint-rounds 5 original.pla result.pla
./ccubes --route ipc --threads 64 --ipc-resume result.pla.checkpoint.pla original.pla continued.pla
```

Resume validates every saved attachment and all required points against the original PLA. It continues at the stored next round, with fresh stall and restart counters. In-flight trials and scalar search state are discarded. An optional elapsed target starts anew. These PLA checkpoints are separate from ordinary projection checkpoints.

Finding a minimum cover of the PI chart is NP-hard. The `--solver=gurobi` option delegates this boundary problem to the Gurobi optimizer. For compilation, Gurobi's path is configured in the Makefile and may need to be adjusted for the local installation and operating system. At runtime, Gurobi searches for a valid license; academic licences are available from Gurobi.

The default `--solver=hybrid` option selects CCubes's own bundled hybrid covering solver. It combines dominance presolve, Lagrangian bounds and reduced-cost fixing, and a bounded branch-and-bound search of the remaining core. The effort levels `--effort=0` to `--effort=2` trade time for stronger bounds within fixed search budgets. The hybrid solver may prove optimality when its lower and upper bounds meet, but exactness is not guaranteed on every run; use `--solver=gurobi` with Gurobi when a proven minimum boundary cover is required.

Use `--weights none` to solve the chart using cube count alone.

Two weighting options are available, for instance the default `--weights=complexity` for weight based on complexity levels (prime implicants with lower number of literals will be given more weight). The option `--weights=sharing` adds additional weight if a prime implicant is shared between multiple outputs.

The Boolean option `--pool` enables equal-cardinality cover pooling. The ordinary boundary solver always runs first, so pooling cannot replace its incumbent with a worse local cover. Alternative-cover discovery starts when the boundary reaches a plateau. On a retained plateau, CCubes chooses a small candidate-discovery budget automatically from the observed PI-chart width: it grows logarithmically and is capped at 20 covers per output. Exact-boundary pooling collects alternative incumbents opportunistically instead of proving a complete ranking of the pool. The preferred incumbent and up to ten solver-ranked seed covers are preserved; remaining candidates are prioritized by marginal cross-output value. A cover is useful when it improves the best cube overlap available to candidate covers of another output, while near-duplicates have diminishing priority. Within the hard cap, CCubes conservatively retains any cover containing an exact cube match in another output's candidate landscape, because higher-order coordination can make such a cover useful even when its pairwise marginal score is zero. The selected discovery limit and generated/valuable/discarded counts are reported in diagnostic output, so experiments remain reproducible without asking users to guess a pool size.

After all outputs have reached their stopping boundary, CCubes performs one final coordination pass over every retained final-level pool, including outputs that stopped earlier. It selects one cover per output whose union contains as few distinct cube rows as possible. Among unions with the same number of rows, it then selects the one with the fewest exact input literals; each output's cheapest-literal tied cover is preserved during pool compaction so this secondary choice is not lost before coordination. The Cartesian product is searched exactly when it contains at most two million tuples; larger products use a deterministic three-start coordinate search. This is an optional lexicographic quality objective over the available candidates, not a proof of the globally smallest shared cover outside the retained pool. With the bundled hybrid solver, “equal-cardinality” means equal to its best feasible cover and is globally optimal only when the reported lower and upper bounds meet. Activating `--pool` automatically selects `--weights=sharing`.

Unlike other minimizers like Espresso (usually single threaded), CCubes is scalable and can handle larger problem instances more efficiently. Where possible, it will use a parallel search process using available CPU cores. Theoretically, its scalability can be extended to distributed computing environments, allowing it to tackle even larger instances by using multiple machines.

Parallel search supports both OpenMP and pthreads. The build automatically uses OpenMP when it is available; otherwise it uses the pthread backend, which is enabled by default. If neither backend is available or enabled, CCubes falls back to serial execution, so users do not need to install OpenMP specifically.

PI coverage patterns from completed complexity levels are kept in a per-output hash index. Worker threads can therefore reject duplicate coverage in constant expected time without scanning the global PI chart under a lock. New PIs use only a short synchronized append, and coverage buckets are rebuilt once after the parallel level completes. This keeps the expensive generation phase parallel even when the PI chart contains tens of thousands of columns.

For fully specified binary point rows in heuristic mode, CCubes automatically chooses between projection and an experimental bounded MMCS-style generator at each level. Small support spaces normally remain on projection. Outside the plateau continuation described above, once a level exceeds 8,192 projection tasks, CCubes screens the estimated branching cost and may give MMCS a transactional trial. Its node budget scales with the estimated projection work, with a floor of 8,192 and a ceiling of 100 million nodes per output, using at most four concurrent trial workers. A completed trial is retained; if any output reaches the budget, every trial append is rolled back to the common level boundary and projection completes the entire level. Thus partial MMCS work can never contaminate a boundary evaluation. Checkpointed runs and input-dash pattern rows remain on projection. Certified mode always uses complete MMCS.

The MMCS-style backend forms the OFF-row difference hypergraph for each ON row and enumerates exact-cardinality minimal transversals using an independently implemented uncovered-edge and critical-edge search. Every cube is assigned to the earliest ON row it covers, preventing repeated enumeration from later ON rows; complete ON coverage and cross-output sharing are rebuilt before the ordinary level-boundary evaluation. The included `examples/mmcs_forced_100x1.pla` fixture demonstrates the intended sparse-transversal regime: its sole PI has six literals, so the projection backend must pass through all 75,287,520 five-input supports before level six, whereas the bounded search reaches the forced level-six transversal directly. Difficult dense transversal families can still require exponential work, which is why automatic selection retains the projection fallback.

Current-level duplicate coverage is pruned after each generation level by default. During generation the coverage index therefore contains completed levels only and remains immutable, avoiding synchronized hash updates in the worker hot path. When pooling (`--pool`) or sharing weights (`--weights=sharing`) are enabled, distinct shareable cube geometries are retained even when their local ON coverage is identical, because they may support different cross-output combinations. The optional `--deterministic` switch additionally canonicalizes PI ordering for reproducible experiments; it does not enable or disable pruning.

Projection validation builds wildcard-aware OFF-row bit masks only for outputs whose OFF set contains input dashes. The same masks accelerate primality checks for shareable projected cubes. Fully specified outputs retain the decoded-index validation and scalar primality paths, so they do not pay the mask allocation or intersection cost.

There is a minimal help system integrated into CCubes. Users can enable diagnostic logging with `--debug LEVEL`; this provides insights into the minimization process and can be useful for troubleshooting. The debug levels are preliminary, and more detailed logging functionality will be added in the future.

Use `--checkpoint-after SECONDS` to save ordinary projection at a safe frontier and exit. Resume with `--resume FILE` to recover the input and output paths. By default, the first checkpoint path is the source basename prefixed with `chk_`. On resume, another `--checkpoint-after` saves over that checkpoint unless a new path is supplied.

`--checkpoint-every=<sec>` adds periodic checkpoints without ending the process. At each interval, the projection workers stop at a safe shared frontier, CCubes atomically replaces the checkpoint file, and generation continues at the same complexity level. When both thresholds have passed, the save ends the current invocation. For example, a seven-hour resumed run with hourly checkpoints is:

```sh
./ccubes --threads 16 --checkpoint-after 25200 --checkpoint output096.chk \
  --checkpoint-every 3600 --resume output096.chk
```

Checkpoint polling occurs during interruptible projection generation. A long covering solve can delay a save until generation next reaches a safe point. Checkpoints apply to ordinary runs without complete-prime certification. Version 11 saves the earliest unfinished task across workers. Versions 8 through 10 can still be resumed. The reader discards the retired continuation horizon from version 10. Version 8 replays the interrupted level from task zero while retaining its saved chart. Each save writes to an exclusive temporary file beside the target and replaces the previous checkpoint after the write succeeds.

An older checkpoint saved with `--bits-per-word=128` can be loaded if its input fields fit in a single 64-bit word (up to 32 inputs when each uses two bits). For a wider legacy checkpoint, rerun from the original PLA because the saved prime implicants may be invalid.

The binary checkpoint file can be inspected using the `--inspect` option with various progress information in the metadata.

Compile the binary according to your system using `make`, with various options and customization indicated in the Makefile.

The destination .pla file is optional. If not specified, the result uses the input basename prefixed by `ccubes_` for ordinary runs or `progressive_` for IPC.

## LUT network synthesis

```sh
./ccubes --lut source.pla result.blif
./ccubes --lut 4 source.pla result4.blif
```

Use `--lut [K]` to synthesize and optimize a BLIF network. K sets the maximum number of inputs per LUT and ranges from 4 to 8. The default is 6, so `--lut`, `--lut 6` and `--lut=6` are equivalent. Use `--threads N` to set the team size. Each new run saves checkpoints beside the BLIF in `DEST.lut-state`, adding a numeric suffix if needed. Ordinary IPC commands still emit PLA files.

Use explicit binary input points with `.type fr`. An output dash leaves that bit unconstrained. Missing points are free. Duplicates must agree on the specified bits. The network preserves the input and output order and uses supplied labels when present. For unlabeled ports it generates positional names. The current mode rejects dashed input patterns and additional PLA directives such as `.phase`.

For each output the solver first tries a single LUT, then a child LUT feeding a parent with up to K − 1 primary inputs. Opposite labels at the same parent address must yield different child values. A two-coloring of the corresponding address graph supplies the child truth table.

For outputs that still need a network, one team builds and polishes each IPC cover in turn. BG then refines the covers jointly, keeping the direct solutions fixed. This can take longer than independent synthesis. The final network must pass simulation of every specified bit and a fan-in check before publication.

Packing tries both direct wiring and shared conjunctions of two to four signed inputs. A subset search partitions blocks of at most 16 literals and reprices factors by estimated reuse. A gate can combine several products if their union uses at most K signals. Spare pins can absorb partial sums.

The searches are heuristic. Single-LUT support enumeration uses pair masks for at most 64 inputs and 160 points per output. Larger problems use greedy projections with restarts. The two-LUT trial uses at most 512 points. A missed support does not prove infeasibility. Native node counts do not predict the result of resynthesis by an external mapper.

### BG optimization

The first step (B) tries to find a polarity for each varying input of the current output. Opposite labels at adjacent points force directions. A regularized logistic fit proposes any remaining directions. The fit only suggests signs. For each ON point, the algorithm checks that the conjunction of all its matching preferred literals excludes every OFF point. This certifies a unate completion on the observations, including tables with unspecified bits. The check can miss other valid orientations. A conflict, failed check or fit outside the resource limits (128 varying inputs and a bounded workspace) leaves IPC unrestricted. The restriction applies to seed construction, pricing and polishing. Subsequent refinement can use either sign.

For each IPC seed, the bounded master search shares 80,000 nodes across targets. It charges warm search and a serial probe to the same budget, divides remaining work among 12 logical tasks and takes the first successful task in rank order. Private-row pricing also uses 12 logical tasks with up to 2,048 search nodes each. The thread setting limits how many tasks can run at once. These budgets replace timing-dependent stopping in the LUT seed search. Ordinary IPC retains its existing policy.

The first complete ordinary pricing batch that adds no column triggers one extra search before expansion. It considers up to 32,768 pairs of positively priced ON rows in decreasing order of combined price. It skips pairs already covered together and pairs whose common permitted literals cannot exclude every OFF row. Up to 64 greedy starts must cover both rows of their pair. Recovery and literal polishing use the resulting chart. These are search limits, with no guarantee of an optimal cover or a particular mapped area.

The initial IPC search still seeks a small product cover. The new search retains the IPC columns (up to 64 MiB of patterns per scalar solve), adds new conjunctions targeting the ON observations that would lose their last provider, and solves the chart again using literal costs and reuse discounts. The scalar recovery tries both fresh covers and one- and two-column exchanges. Every accepted scalar change strictly reduces W + F. W counts each product's literals once per attached output. F counts signed literal occurrences after deterministic factoring within each output. The extractor repeatedly selects the largest saving among common signed divisors of up to four literals, with a bounded window on wide terms and a recursion limit of 32.

In joint refinement the primary objective is W + F. The second step (G) breaks ties by minimizing repeated pairs of signed literals across outputs. If a pair occurs together in products of d distinct outputs, its contribution is max(d − 1, 0). Multiple occurrences in a single output count once. Direct outputs participate even though their expressions stay fixed. The remaining tie breakers are estimated AIG mapping area, packed node count and distinct product count. An exact tie preserves the earlier choice. Lower scores do not guarantee lower mapped area.

Each sweep tries a joint transfer and local edits on the current design. All accepted changes must preserve every specified bit. A new record of at least one part in a thousand in either W + F or estimated area resets the stall count. After one weak sweep, the solver can focus on productive outputs and neighbors affected by factor changes. A restricted sweep requires a full check before stopping. A full sweep without an accepted edit or a full sweep reaching two consecutive weak results ends refinement.

### Checkpoints, replay and MPI

Resume and replay default to K = 6. For any other width, specify the original width with `--lut K`.

Use the directory reported by `LUT_RUN`. Five-minute snapshots are serviced at safe points. A long output or transfer can delay a snapshot. Checkpoints contain the seed, ordered charts, committed edits, random generator and stopping state as applicable. Preserve the directory as a unit.

```sh
./ccubes --lut-resume result.blif.lut-state --threads 8 source.pla continued.blif
./ccubes --lut-replay result.blif.lut-state --threads 8 source.pla replay.blif
```

Resume requires the original input bytes, K, executable, rank count and team size. It checks both rolling generations and uses the latest intact state. A finished run can emit its network again. Replay starts in a fresh directory from the frozen post-IPC baseline. It skips direct synthesis and seed generation and permits another executable or team. Replay timings exclude initialization.

Integrated synthesis processes one unresolved output at a time, sharing the work across the requested team. In a Discovery MPI build, ranks divide pricing for the same output and cooperate in eligible recovery steps. Rank zero owns the checkpoints, verifies the result and performs post-IPC refinement using its local workers. Other ranks wait during that phase. The build uses C++17 and CommonCrypto on macOS or OpenSSL development headers and libcrypto on Linux.

### Optional ABC selection

After native synthesis, use Python 3 and Berkeley ABC to compare the final two completed refinement rounds. This step is optional. The solver and its native BLIF need neither dependency.

```sh
./ccubes --lut --threads 8 source.pla result.blif
python3 scripts/select_lut.py --abc /path/to/abc --jobs 2 source.pla result.blif.lut-state selected
```

Use the state directory printed in the run log and a new output directory. The selector checks the source digest, terminal state and round files. It reads K from the completed checkpoint and maps each distinct cover once using that width in all 40 ABC passes. For K = 6 the selector uses the original `scripts/lut6.abc` file byte-for-byte. For other widths it changes only the `-K` arguments in the generated script. The selector checks that every mapped LUT has at most K inputs and records K as `lut_size` in `selection.json`. One refinement round provides a single candidate. A direct-only design supplies its final cover. The default is one ABC process. With `--jobs 2`, two distinct covers can run concurrently, each with a single OpenMP thread.

The selector verifies both PLAs and mapped networks against every specified output bit, retaining duplicate observations. It compares mapped node count, then depth, then prefers the later round. A failed comparison publishes no selection. The selected directory contains `cover.pla`, `mapped.blif`, `selection.json` and the individual mapping records. The normalized PLA omits labels. The JSON records the original labels and ABC ports in the same positional order, along with input, executable, script and result digests. The original state and native BLIF remain intact.

## Distributed IPC pricing

For IPC, build with `make ccubes CC=mpicc FP_FLAGS=-DCCUBES_DISCOVERY_MPI`. Run one process per node, for example `mpirun -np 2 ./ccubes --route ipc --threads 64 input.pla result.pla`. The coordinator distributes untimed greedy candidate construction and the roots of exact pricing searches. It merges the candidate batches, solves the cover and coordinates recovery. Each process uses its own thread and worker-memory allowance. A timed search can return a different feasible cover with a different number of nodes.

Reweighted local search also uses the discovery MPI ranks. Each restart family stays on one rank and retains its learned row weights between rounds. The coordinator shares the incumbent, checks returned covers and assigns one iteration allowance per round across all families. With a wall-clock budget, the ranks share the search deadline. The `CCUBES_MPI_RWLS` log reports the peak number of active ranks and workers, the number of restart families and the number of rounds.

In the pthread-enabled MPI build, ranks also share branches of the ordinary native IPC fallback. Each rank can give its branches to local workers. The native master shares one node allowance across ranks, local workers, targets and portfolio profiles. Warm search also draws from that allowance. With `--ipc-effort 1` the starting allowance is 400,000 visits. Use `--ipc-fallback-nodes 400000` to keep it fixed. The coordinator validates a returned cover and records an incomplete search when a limit interrupts exploration. The `CCUBES_MPI_FALLBACK` log gives the target, participating ranks and workers, remaining allowance, visits and outcome.

### Automatic four-worker groups in terminal recovery

Native IPC switches to independent four-worker groups when the allocation can run at least 32 complete groups (128 workers). The first 32 alternate between uninterrupted mixed search and one-row pricing. Each mixed group runs two current RWLS workers and two R4 coupled-exchange workers, with twelve restarts for each team. A pricing group uses the same search until it observes a solution one cube below its incumbent that misses exactly one ON row. It can then spend part of its own remaining time generating and validating new columns, and resume on its private enlarged pool.

With 64 groups (256 workers), 16 run uninterrupted mixed search, eight use four current RWLS workers, and 40 use one-row pricing. Each additional block of 64 groups repeats that allocation. The coordinator chooses the smallest returned cover, breaking equal cube counts by literal count. It validates the winning cube patterns against the original ON and OFF rows before accepting them. A feasible result establishes an upper bound on the minimum cover size.

The default terminal portfolio gets up to 30 seconds. An existing recovery deadline or explicit terminal reserve governs the time available. Pricing, restarting and acceptance of local improvements share that clock. The native build requires a C++17 compiler for the group implementation. On CARC, either allocate one rank per node with 64 workers, or sixteen ranks per node with four workers each. Set `OMP_NUM_THREADS` to the cores per rank and use Slurm core binding. The `CCUBES_RWLS_PORTFOLIO` summary reports active groups, roles, pricing triggers, and the initial and final cube counts.

## Distributed systematic search

Build with an MPI compiler wrapper and run one process per node. Give each process the cores assigned on that node. The coordinator gathers each completed generation level, solves its output charts and writes the PLA. All processes must read the same input and checkpoint files.

```sh
make ccubes CC=mpicc FP_FLAGS=-DCCUBES_SYSTEMATIC_MPI
mpirun -np 2 ./ccubes --route e0 --deterministic --threads 64 input.pla result.pla
```

For fixed multi-rank teams with periodic checkpoints, the normal batch limit is `32 × max(32, ranks × threads)` combinations. At 16 ranks with 64 threads each, this gives 32,768 combinations between synchronization points. Within 50 ms of a checkpoint deadline the coordinator switches to the shorter polling interval. Hard stops and overlapping proofs retain short batches. A fixed run without checkpoints or overlap processes the rest of each level in one dispatch. Automatic teams keep their adaptive block policy.

A full MPI worker chart grows by up to 32,768 PIs. The solver sums the bytes per PI across active outputs and budgets one increment at up to 256 MiB per rank, subject to one sixteenth of its detected memory share and any reported Slurm memory allocation. Very wide charts can grow by as little as one PI. This bounds spare capacity for growth. Live charts, temporary copies and the covering solver require additional memory. The initial reservation, MPI collection and single-rank policy are unchanged. Use `--debug 1` to inspect `CCUBES_PI_GROWTH` and `CCUBES_PI_BATCH`.

A saved projection checkpoint can resume with a different number of processes. On a fresh binary-point run, the optional `--systematic-sat-overlap SECONDS` reserves one coordinator core for checked SAT after a plateau. Its per-output time allowance includes time spent waiting. Use it with at least two ranks and two coordinator cores. Pooling, checkpointing and `--certify-systematic` each require a separate run.

## Usage

Use descriptive long options. Options taking values accept either `--name VALUE` or `--name=VALUE`. Boolean switches take no value. Use `--` before filenames beginning with a dash.

```sh
./ccubes --threads 8 --solver hybrid --effort 1 --pool source.pla result.pla
./ccubes --certify --deterministic source.pla result.pla
./ccubes --certify-systematic --deterministic source.pla result.pla
./ccubes --route ipc --threads 8 --ipc-time-target 180 source.pla result.pla
./ccubes --inspect run.chk --inspect-level 1
```

## Complete argument reference

The following table lists all formal arguments printed by `./ccubes --help`.
The CCubesIPC development checks compare this table with the built executable's help. Update the reference when an argument, allowed value, or default changes.

```text
ccubes [options] source.pla [dest.pla]
ccubes --resume FILE [options]
ccubes --inspect FILE [--inspect-level 0|1]
```

Arguments with values accept either `--name VALUE` or `--name=VALUE`. A dash in the Value column means a Boolean switch that takes no value. `--` ends option parsing. Deprecated short aliases and their replacements are listed in [CONFIGURATION.md](CONFIGURATION.md#short-option-migration).

| Argument | Value | Meaning |
| --- | --- | --- |
| `--bits-per-word` | `8`, `16`, `32`, `64`, `128` | Ordinary PI packing width. The default is `64`. Legacy `128` uses `64`. |
| `--threads` | Integer ≥ 0 | CPU worker threads; `0` (default) selects available cores. |
| `--weights` | `none`, `complexity`, `sharing` | Ordinary cover weighting; default `complexity`. |
| `--solver` | `hybrid`, `gurobi` | Ordinary cover solver; default `hybrid`. |
| `--effort` | `0`, `1`, `2` | Ordinary hybrid solver effort; default `0`. |
| `--deterministic` | — | Canonicalize ordinary PI ordering; not a guarantee of identical time-limited or IPC results. |
| `--certify` | — | Complete-prime enumeration and exact cover for supported binary point inputs. |
| `--certify-systematic` | — | Certify each ordinary output with IPC global pricing, weighted integer search and SAT as needed. |
| `--certification-time-limit` | Positive seconds | Shared post-minimization deadline per output, including proof checking. |
| `--lut` | Optional integer 4–8 (default 6) | Synthesize an optimized BLIF network from binary `.type fr` points with at most K inputs per LUT. |
| `--lut-resume` | Directory | Continue the latest verified integrated search state using the original PLA. |
| `--lut-replay` | Directory | Start refinement from the saved post-IPC state in a new directory. |
| `--single-output` | — | Minimize outputs independently and write separate one-output products. |
| `--pool` | — | Enable bounded equal-cardinality cover pooling; implies sharing weights. |
| `--lock-stats` | — | Report PI-insertion lock contention. |
| `--checkpoint-after` | Nonnegative seconds | Elapsed time in the current invocation before requesting an ordinary projection checkpoint and exit. `0` disables. |
| `--checkpoint-every` | Nonnegative seconds | Interval between ordinary generation checkpoints. Generation continues after each save. `0` disables periodic saves. |
| `--checkpoint` | File path | Checkpoint save path. Requires a positive `--checkpoint-after` or `--checkpoint-every`. If omitted, the path is derived from the source or resumed checkpoint. |
| `--resume` | File path | Resume an ordinary generation checkpoint. |
| `--inspect` | File path | Inspect a checkpoint and exit. |
| `--inspect-level` | `0`, `1` | Inspection detail: progress (`0`, default) or full metadata (`1`); requires `--inspect`. |
| `--debug` | `0`, `1`, `2` | Logging detail: warnings, information, or trace; logging is off unless requested. |
| `--debug-file` | File path | Write debug logging to this file; otherwise use standard error. |
| `--log-file` | File path | Append run diagnostics and solver logs for any backend and output count; defaults to debug level `1` unless `--debug` is supplied. |
| `--help` | — | Print usage and the complete argument list, then exit. |
| `--progressive-cover` | — | Select IPC; equivalent to `--route ipc`. |
| `--ipc-repair` | — | Enable native IPC repair and repair-weighted pricing. Standard native IPC enables them by default. |
| `--ipc-no-repair` | — | Disable native IPC repair and repair-weighted pricing. Fast IPC defaults to this setting. |
| `--ipc-fast` | — | Select fast IPC. Recovery stops at the verified lower bound for the current pool and ends an ordinary retry loop after one round that fails to reduce the best number of uncovered rows. Native IPC automatically polishes literals with early stopping. Exact pricing defaults to off. No per-output time target is required. |
| `--route` | `auto`, `ordinary`, `ipc` | Select the minimization pipeline; default `ordinary`. The legacy value `e0` means `ordinary`. |
| `--load-pool` | File path | Load a validated single-output IPC pool and continue normal minimization. |
| `--save-pool` | File path | Save the validated single-output IPC pool. |
| `--global-bound-time-limit` | Nonnegative seconds | Optional IPC global-bound budget; `0` disables. |
| `--ipc-master` | `native` | Select the native IPC restricted master (default). |
| `--memory-mb` | Positive integer | IPC process memory envelope in MiB. |
| `--ipc-exact-pricing` | `0`, `1` | Search for additional cubes with exact pricing, including re-pricing neighbourhoods when full-table pricing stalls. Default `1`. Exact pricing gets additional time beyond the IPC target. |
| `--ipc-fallback-nodes` | `auto` or a positive integer | Shared bounded-finish allowance per native IPC master solve. The default adapts to measured parallel throughput. |
| `--ipc-effort` | `0`, `1`, `2` | Native IPC master effort; default `0`. |
| `--profile-pricing` | `0`, `1` | IPC pricing telemetry; default off (`0`). |
| `--ipc-stall-rounds` | Positive integer | Consecutive joint misses before stopping. Default 3. |
| `--ipc-checkpoint-rounds` | Positive integer | Also archive the best cover every N follow-up rounds. |
| `--ipc-resume` | File | Resume a saved joint cover after rechecking the original PLA. |
| `--ipc-seed-seconds` | Nonnegative seconds | Optionally shorten the scalar share of a fresh `--ipc-wall-time` run. |
| `--ipc-portfolio` | 0 or 1 | Enable adaptive joint strategies and recombination of verified covers. Default `0`. |
| `--ipc-wall-time` | Nonnegative seconds | Shared elapsed target for native multi-output binary IPC, including joint search. Default `0` disables it. |
| `--ipc-time-target` | Nonnegative seconds | Soft per-output IPC wall target; `0` disables. Finishing work can exceed the target. |
| `--ipc-terminal-reserve` | Nonnegative seconds | Set aside part of the IPC target for sustained local search over the final pool. Default `0` disables it. A positive reserve requires a larger `--ipc-time-target`. |
| `--ipc-terminal-patience` | Nonnegative seconds | End the reserve early after a period without a smaller cover. The default is `8` seconds, capped at the duration of the main IPC search. Use `0` to disable early stopping for lack of progress. |
| `--systematic-weighted-seconds` | Nonnegative seconds | Weighted search and checking per output. Default `10`. `0` skips the stage. |
| `--systematic-native-sat-seconds` | Nonnegative seconds | SAT and checking per output. Default `2`. `0` skips the stage. |
| `--systematic-verifier-seconds` | Positive seconds | Separate weighted checker time per output. Pauses the weighted search clock while checking. |
| `--systematic-certification-work` | Nonnegative integer | Combined weighted and SAT work per output, including checking. `0` disables the cap. |
| `--systematic-weighted-work` | Nonnegative integer | Weighted stage work per output. `0` disables the cap. |
| `--systematic-verifier-work` | Nonnegative integer | Separate weighted checker work per output. Enables a one-second checker clock by default. `0` disables the work cap. |

The default solver remains the bundled hybrid solver, with effort 0 and complexity weights. Numeric solver values `0`/`1` and weights `0`/`1`/`2` are also accepted. `--threads 0` selects available cores, just like omitting the option. Invalid, empty, out-of-range, or partially numeric values are rejected before opening a debug log or starting minimization.

`--checkpoint FILE` selects the save path and requires a positive `--checkpoint-after` or `--checkpoint-every`. `--inspect-level` requires `--inspect`. `--debug-file FILE` enables logging at level 0 unless `--debug` supplies another level. Repeated settings use the last value; `--pool` always implies sharing weights.

Resume retains the existing checkpoint behavior: saved word width, weights, solver, and pooling settings are restored from the file. Thread count, effort, diagnostics, deterministic ordering, checkpoint timing, and certification are settings for the current invocation. Supply them again when needed.

Short options still work as deprecated aliases during migration. The four former `CCUBES_*` environment switches are retired. See [CONFIGURATION.md](CONFIGURATION.md) for the migration table.


### Choosing a time control

| Job | Switch | What it measures |
| --- | --- | --- |
| Search with IPC | `--ipc-time-target 60` | Soft base search time per output. The terminal reserve comes out of the target. Dedicated pricing and finishing can add time. |
| Pause ordinary projection | `--checkpoint-after 3600` | Time to request a save and exit at a safe projection frontier. Use `--checkpoint-every` for saves that allow the run to continue. |
| Certify an ordinary result | `--certify-systematic --certification-time-limit 60` | Time per output after ordinary minimization. It covers validation, pricing, proof search and checking. |

The ordinary checkpoint and certification clocks can be set in the same command. If the run saves and exits, certification starts only after minimization completes on resume. Include the certification options again when resuming. Active checkpoints and systematic certification require ordinary minimization. IPC timing controls require the IPC route.

## What the result proves

The final PI chart contains the prime implicants retained through the
last completed level for each output. CCubes reports one
`CCUBES_COVER_RESULT` line on stderr for each output of a completed run.
`cover` is the number of cubes for that output.

| Status | Meaning |
| --- | --- |
| `feasible` | The cover satisfies the ON and OFF rows. Optimality is unproved for the reported cover. |
| `pi-chart-optimal` | The solver proved the minimum cube count among the prime implicants in the final chart for that output. A cube outside the chart could still allow a smaller cover. |
| `global-minimum` | A matching global lower bound proves that no cover of the output uses fewer cubes. For example, a valid one-cube cover of a nonempty binary point ON set already meets this bound. |

The bundled hybrid solver can prove a PI chart optimum when its lower bound
meets the cover size. `--solver gurobi` delegates the chart to Gurobi, which
can also take substantial time to prove an optimum. `--certify` generates the
complete prime family and solves its chart. `--certify-systematic` is opt-in
and searches for a global proof after ordinary minimization, with the option
to set a proof budget. A certification run with an unproved output exits
unsuccessfully and preserves the destination. The proofs concern scalar cube
counts. Minimizing the number of distinct rows in the merged multi-output
PLA is a separate objective. Checkpoints do not store PI chart proof status,
so an output already finished at resume is reported as feasible unless
there is a global proof for it.

## Systematic certification

`--certify-systematic` certifies the ordinary solution at its normal stopping point on binary point inputs. It first uses IPC global pricing to lower-bound the cube count for each output. If a gap remains, a bounded integer search enumerates maximal legal sets of ON rows and uses exact integer weights to exclude sets that cannot belong to a cover at the target size. An independent checker reconstructs legal cubes from the care rows and verifies any stronger lower bound before it can affect certification. Input masks, ON-row sets and OFF-row storage are sized to the instance. The stage reports `method=ipc-weighted-integer` when its checked bound closes the gap.

Root pricing can continue beyond 1,024 passes while the last 256 passes have improved the fractional bound. The extension uses up to 64 million additional work units and at most a quarter of the remaining work allowance. The weighted stage checks and retains the bound from its initial weights before searching.

If the checked bound is more than one cube below the incumbent, the weighted stage first tries to decide whether a cover at the lower bound exists. This search uses at most 128 million work units and at most half of any remaining work allowance. Its independent check counts toward the weighted stage deadline. A checked refutation raises the lower bound by one. If the gap remains, the stage searches for a cover one cube smaller than the incumbent. Eligible nodes are re-priced during search. After extended root pricing, the lower-target probe uses the strengthened root weights. Search also uses fixed weights when the additional workspace would exceed the memory limit.

For dashed input rows, `--certify-systematic` validates the union of the candidate cubes against every original ON and OFF pattern. It starts a native SAT query for one fewer cube using one binary witness per care pattern. A missed ON assignment or a covered OFF assignment adds a witness and restarts that target. A checked refutation on these witnesses proves the scalar minimum on the original function, including covers that split an ON pattern across cubes. The pattern stage uses the shared certification time limit or the native SAT stage clock and charges the combined work budget. It can finish unproved when a limit is reached.

The built-in SAT fallback asks for one fewer cube directly from the ON and OFF rows. Its independent in-process hint checker verifies refutations, reported as `method=native-rup`. Both search stages validate a smaller cover before using it. Each stage is subject to a 128 MiB solver memory budget. If any output remains unproved, the command exits unsuccessfully and preserves the destination. The certificate concerns scalar cube counts. The merged PLA row count is a separate objective.

The default allowances are **10 seconds for weighted search and bound checking** after initial IPC pricing and **2 seconds for SAT and checking** once the weighted stage and validation of any improved cover finish.

Use `--certify-systematic --certification-time-limit=60` to give each output 60 seconds after ordinary minimization. The clock covers cover validation, IPC pricing, weighted search, SAT, and proof checking. Weighted search and checking can use all the time left after pricing. SAT uses the remainder if weighted certification exits early with a gap. The solver checks the deadline at safe interruption points, so a step already in progress can finish after it.

The automatic weighted checker gets a cumulative work allowance up to the search work plus one eighth. This extra work is charged within the weighted stage's time allowance and any applicable work caps. An unfinished check leaves the last verified bound in place. Stage timing can give the weighted checker separate time and pause the weighted search clock while it checks. Separate stage limits and `--certification-time-limit` are mutually exclusive. [Advanced certification controls](CONFIGURATION.md#systematic-certification)

Certification runs independent outputs concurrently using up to `--threads`, capped at 12 active outputs. Each active output gets its own solver, checker and budget. Multi-output runs give each pricing call one thread. For a single output, IPC pricing can use the requested threads while SAT runs on one thread. `CCUBES_SYSTEMATIC_BATCH` reports the worker count and elapsed certification time.

Run `make test` in the CCubesIPC development workspace with the local test files installed to check the native solver, proof checker, weighted cover search and certification CLI.

## Native IPC

Use `--route ipc` for the native incremental prime-cover solver. It handles constant outputs directly and solves and merges supported outputs independently. With `--route auto`, eligible wide or dense inputs can select IPC. Ordinary-only requests such as checkpoints, certification, pooling, and an explicit Gurobi solver keep the ordinary route when automatic routing is selected. The `CCUBES_ROUTE` line records the choice and reason.

IPC defaults to the native master at effort zero with greedy and exact pricing, full-pool reweighted local search (RWLS) for recovery, and automatic literal polishing. Standard native IPC also enables repair and repair-weighted pricing. Use `--ipc-no-repair` to disable both. Fast IPC leaves both off unless you pass `--ipc-repair`. It runs without Gurobi. The ordinary route retains its optional Gurobi solver and falls back to the hybrid solver if Gurobi support was not built in. Without an IPC time target, the native search stops starting new pricing rounds after 180 seconds without a decrease in cube count. Finishing then runs. An explicit IPC target is soft. Exact pricing extends the target. The optional global-bound stage has its own allowance. On a single-output run, the solver can publish validated incumbents atomically as it progresses.

Literal polishing preserves cube count in both modes and stops after a pass shortens no cubes, or when a later pass shortens fewer than one quarter as many cubes as the preceding pass. At most four passes run. Existing commands should omit both `--literal-polish` and `--literal-polish-time-limit` and their values.

On binary point inputs, native IPC searches for a cheaper combination of exactly K columns, where K is the current product count. Each column costs its number of specified input bits. IPC checks the retained pool first. If that search finishes with work left, IPC can try a temporary chart with additional short cubes. It can also try this step when the retained pool contains exactly K columns.

For each ON row, IPC looks for the fewest specified bits that exclude every OFF row. It tries complete levels up to five literals, subject to any smaller support limit. It prefers the cube covering the most ON rows, breaking ties in favour of new coverage when work permits. An equally short cube covering fewer or different rows can be useful together with other products. IPC can keep these alternatives in a shared reserve of at most one additional slot per ON row. It skips an alternative if a retained column covers all its ON rows at equal or lower cost.

When affordable, the chart solver also removes such dominated choices from branching. Any cover using a dominated column can replace it with the column that dominates it. If that column is already selected, the dominated one can still fill a spare slot to keep exactly K distinct columns. The solver keeps the full list for this purpose.

IPC rechecks and polishes each improving candidate. After joint and pair finishing, it considers the retained result first and the expanded result second. Each accepted replacement must improve the final PLA by distinct product count first, then by total input literals on those products. Saved pools, pricing and bound calculations precede both searches.

This step applies to covers of 2 through 128 products with at most four million column input positions. Both chart searches share 262,144 work units per master and use up to 16 MiB of workspace within the worker allowance. Dominance filtering must fit one eighth of the remaining chart work. Generating short cubes has a separate allowance of 262,144 estimated work units, including chart preparation and coverage comparisons. IPC skips expansion when the chart or first support level exceeds the allowance.

`CCUBES_IPC_LITERAL_COVER` reports the retained search. `CCUBES_IPC_SHORT_COLUMNS` reports depth, primary cubes generated, tied alternatives kept before merging, and columns added or shortened. `CCUBES_IPC_SHORT_COVER` reports the expanded search when the chart changed. A completed search applies only to that chart and K. Other legal products may exist. `CCUBES_IPC_LITERAL_SELECTION` and `CCUBES_IPC_SHORT_SELECTION` report accepted changes after comparing the merged PLA.

Fast native IPC finishes single-output binary point functions by trying to replace several products together. It starts from the polished cover and generates additional cubes, trying up to three literals first. A longer cube can join ON points that shorter cubes cover separately. The chart solver tries increasing product counts, then minimizes literals at the first feasible count. IPC validates and polishes the full proposal, checks it again, and accepts only fewer products or fewer literals at the same count.

Each exchange handles up to 64 ON points, 64 products and 64 input positions. For larger ON sets, IPC holds broad products fixed and works on the points they leave uncovered. The second exchange gives those products priority for replacement. Later exchanges vary which products stay fixed using a reproducible order. Every exchange checks the entire OFF set. For wide inputs, equivalent or complementary columns on the remaining ON points and all OFF points can share one position. Inputs used by the products under consideration have priority. IPC skips the exchange if they require more than 64 distinct positions.

This pass is eligible with 2 to 128 products and up to 1,024 ON and 1,024 OFF points. Preparation must fit the work and memory limits. When the input width, both point counts and the product count each fit in 64, the limit is 262,144 estimated work units. Larger problems allow 33,554,432 units across up to 64 exchanges. When products must stay fixed, each exchange can spend at most 4,194,304 units. Setup and generation together can use up to half the total. Each exchange chart holds at most 256 columns. Workspace is limited to 16 MiB within the process budget. Validation and normal literal polishing are separate from the chart work limit.

For 65 to 256 ON points and at most 16 inputs, fast IPC can also try replacing the entire cover after these exchanges. It groups ON points by their values on each allowed input subset and discards groups that intersect an OFF point. The additional chart can hold 1,024 columns. IPC skips this step if chart generation exceeds 16,777,216 work units or available storage.

A bounded branch-and-bound search uses a linear relaxation to guide product selection. It first tries to remove products, then minimizes literals with the best product count as an upper limit. The first phase may spend up to one quarter of the 268,435,456 search work units. The second can use the rest. Branching stops at depth 32. The same workspace limit, validation, literal polishing and acceptance rules apply. `CCUBES_IPC_FULL_CHART` reports the additional search when it runs. Its floating-point decisions provide no optimality certificate.

`CCUBES_IPC_FAST_COVER` reports the first chart’s dimensions, exchange count, exchange work, search limits and final change including any full-chart improvement. Completion refers to the attempted exchanges. The result remains heuristic. Saved pools and earlier search diagnostics describe the cover before finishing. `CCUBES_COVER_RESULT` reports the final cover.

Both standard and fast native IPC can improve a large single-output binary point cover using only the input PLA. After any pool save and the first literal polish, IPC looks for products whose uniquely covered ON points could move to other products. A receiving product can pass some of its own points to another. IPC generates cubes from the inputs those points agree on and checks them against the OFF set.

For each group of up to 28 products, IPC holds the remaining products fixed and covers every ON point they leave exposed. A local chart has at most 256 rows and 1,024 columns. The first pass explores up to three levels of transfers. Further passes rebuild the groups around the improved cover, vary the order and try chains up to six levels deep. They also try to preserve points shared within a group. IPC can reuse up to 2,048 additional legal cubes generated or displaced during this run. This temporary collection leaves the saved pool unchanged.

Each pass tries up to 96 groups. IPC stops after six consecutive passes without improvement, 48 passes in total, exhaustion of useful groups or a resource limit. Without a time reservation, all passes share the original finishing limits of 2 billion setup and 268,435,456 branch-and-bound work units. On timed runs, once the incumbent qualifies, IPC can move 10% of the base search target remaining after any explicit terminal reservation, up to 15 seconds, from ordinary search to repeated exchanges. The first pass retains its own finishing limits. The extra passes use the reserved time, with cumulative limits of 19 billion setup and 1.6 billion search work units. The search target is soft. Recovery, exact pricing and final validation and polishing can extend elapsed time.

This search applies to covers of 129 to 1,024 products, at most 128 inputs, at most 32,768 distinct points of each label and at most 65,536 retained columns, subject to available workspace. IPC validates proposed covers and compares the polished result with the normally finished cover, preferring fewer products and breaking ties by fewer literals. `CCUBES_IPC_LARGE_CHART` reports the first pass, final proposal, number of passes, retained alternatives, uses of retained cubes in improving proposals and time spent. `CCUBES_COVER_RESULT` reports the published cover. The search is heuristic.

`--threads` is an upper limit, further limited by the CPUs available to the
process. Linux affinity restrictions are respected. Pass the allocation size
explicitly on batch systems that do not bind the process to its allocated CPUs.
Repeated Lagrangian kernels learn their team size from timed work on the current
machine. Arithmetic reduction order stays fixed across team sizes.
Native dual logs report the actual reduced-cost and slack team sizes as
minimum/mean/maximum, along with the number of serial calls out of all calls.

For IPC local search, the default number of restart families depends on the
current cover size and chart dimensions. Families run in groups of four.
The memory budget and, in work mode, the iteration budget can reduce how
many families run. Changing the thread count changes how many can execute
at once. With default work settings, the first round has at most 524,288
iterations and each family receives at most 8,192. The solver increases
both allowances together on progress-driven retries.

When a systematic generation level finishes, the OpenMP build finalizes
up to two output charts concurrently within the thread limit. Each chart
retains the same ordering and duplicate-coverage rules.

Exact pricing adds validated candidates to the native cover pool. When a full-table call finds no new candidates, subsequent calls also try replacing groups of cubes in the current cover. Each pricing search has a two-second allowance. IPC adds the time spent in this stage to the search deadline so that it can still spend its regular allowance on greedy pricing and recovery. The candidates found can vary between runs because pricing uses a wall-clock limit. Set `--ipc-exact-pricing 0` to skip this stage.

For example, `--route ipc --ipc-time-target 60 --ipc-terminal-reserve 15` gives the main IPC search a 45-second target and reserves up to 15 seconds for local search over the retained columns. The reserve can finish early after the patience interval or when the retained pool already has a proven minimum cover. The patience check runs between search rounds.

Use `--save-pool` to retain a single-output IPC pool and `--load-pool` to validate and continue minimization from a compatible pool. These files have a different format from ordinary checkpoints. Restricted-master bounds and proofs apply to the retained pool. A global bound requires separate verification against the full pricing domain.

### Run logs

Use `--log-file FILE` to append diagnostics from either route. It defaults to information level. Set `--debug` to change the level or `--debug-file` to send debug output to a separate file. Keep logs separate from inputs, outputs, checkpoint and pool files. Help and checkpoint inspection still use standard output.

## Verification

The ordinary and IPC regression suites are maintained locally in the CCubesIPC development workspace.

## Automatic resources for systematic projection

Run `./ccubes --route ordinary --threads auto input.pla cover.pla` to choose a projection team on the current machine. Each trial searches a fresh block and retains its results. The selector compares median time per combination, including dispatch, across progressively larger teams. During long levels it measures larger blocks again as chart growth changes throughput. It requires a 10% improvement to keep a larger team. With a systematic MPI build it also tries different numbers of active ranks within the allocation. All allocated ranks still participate in level synchronization and chart exchange. Use `--debug 1` to log the requested ranks, threads, block sizes and elapsed times. A fixed positive thread count uses the specified team up to the process limit. Omission and `--threads 0` use the existing available-core setting. IPC recovery, MMCS generation and the covering solver have their own worker policies.

The optional Slurm launcher uses Python 3.6 or later and a systematic MPI executable on a shared filesystem. Build with `make ccubes CC=mpicc FP_FLAGS=-DCCUBES_SYSTEMATIC_MPI`. Load the compiler and MPI environment appropriate for both login and compute nodes. This command previews an e0 submission on CARC.

```sh
./ccubes-slurm --partition main --constraint epyc-7513 --account fiss_2010 \
  --mpi pmix_v5 --max-nodes 16 --time 01:00:00 --dry-run input.pla cover.pla
```

Omit `--dry-run` to submit. The launcher reports Slurm's job ID. It selects a homogeneous node family, requests one process per node, and enables automatic projection within that allocation. Use `--nodes N --threads T` to reproduce a fixed configuration. The default solver is hybrid at effort zero. Use `--solver gurobi` for exact chart selection with a licensed build.

On a new machine or unfamiliar workload, the launcher requests one node. Completed runs save timings under `~/.cache/ccubes/slurm` (override with `--history`). The next comparable submissions try more nodes after three samples at the current count. Very short PI searches stay on one node when search takes less time than launch overhead on all three baseline runs. The comparison uses whole-step wall time, including launch, chart collection and covering. Hardware, executable, solver and thread settings partition the history. Nearby PLA dimensions and care densities can share observations, adjusting the PI component by rows, outputs and the number of combinations at the deepest observed level. This is an estimate for a new input. It excludes queue wait. Concurrent submissions can choose the same allocation before the first finishes.
