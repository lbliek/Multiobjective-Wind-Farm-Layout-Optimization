#!/bin/bash -l

#SBATCH --job-name=wf_cheap_all

#SBATCH --clusters=wice

#SBATCH --partition=batch_icelake

#SBATCH --account=lp_h_vsc35294

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=8

#SBATCH --mem=24G

#SBATCH --time=24:00:00

#SBATCH --output=/data/leuven/352/vsc35294/windfarm_hpc/full_run_logs/%x-%j.out

#SBATCH --error=/data/leuven/352/vsc35294/windfarm_hpc/full_run_logs/%x-%j.err



set -euo pipefail



REPO=/data/leuven/352/vsc35294/windfarm_hpc/final_run_repo

GENERATOR="$REPO/generator"

VENV=/data/leuven/352/vsc35294/windfarm_env

LOGDIR=/data/leuven/352/vsc35294/windfarm_hpc/full_run_logs



module --force purge

module load cluster/wice/batch_icelake

module load Python/3.13.5-GCCcore-14.3.0

source "$VENV/bin/activate"



export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export PYTHONUNBUFFERED=1



cd "$GENERATOR"



run_normal () {

    script="$1"

    python -u "$script" \

        > "$LOGDIR/${script%.py}-${SLURM_JOB_ID}.out" \

        2> "$LOGDIR/${script%.py}-${SLURM_JOB_ID}.err"

}



run_nsga_50 () {

    script="$1"



    python -u - "$script" \

        > "$LOGDIR/${script%.py}-${SLURM_JOB_ID}.out" \

        2> "$LOGDIR/${script%.py}-${SLURM_JOB_ID}.err" <<'PY'

import sys

from pathlib import Path



p = Path(sys.argv[1])

source = p.read_text()



if "nr_of_problems = 3" not in source:

    raise RuntimeError(f"Expected nr_of_problems = 3 not found in {p}")



source = source.replace(

    "nr_of_problems = 3",

    "nr_of_problems = 50",

    1

)



exec(

    compile(source, str(p), "exec"),

    {

        "__name__": "__main__",

        "__file__": str(p),

        "__package__": None,

    },

)

PY

}



run_normal run_all_A_instances_RandomSearch.py

run_normal run_all_B_instances_RandomSearch.py

run_normal run_all_C_instances_RandomSearch.py



run_normal run_all_A_instances_NSGA2.py

run_nsga_50 run_all_B_instances_NSGA2.py

run_nsga_50 run_all_C_instances_NSGA2.py

