
Wind Farm Layout Optimization - Final Experiment Results



Git commit used:

c9a6eaf - Update LCOE formula with feedback from TNO.



Experiments:

- RandomSearch: Classes A, B, C - 50 problems each

- NSGA2: Classes A, B, C - 50 problems each

- qLogNEHVI: Classes A, B, C - 50 problems each

- qLogNParEGO: Classes A, B, C - 50 problems each



Total result CSV files: 600



All algorithms used:

- 500 evaluations per problem

- seed 2026



Notes:

- The upstream B/C NSGA2 scripts contained nr_of_problems = 3.

  These were run with 50 problems using an in-memory wrapper without modifying the source files.

- qLogNEHVI and qLogNParEGO were parallelized using a Slurm array.

- No expensive-array tasks ended in FAILED, TIMEOUT, OUT_OF_MEMORY, or CANCELLED state.



Folders:

results/  - experiment CSV files

logs/     - Slurm stdout/stderr logs

wrappers/ - Slurm wrapper scripts used for the HPC runs

