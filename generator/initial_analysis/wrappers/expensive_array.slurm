#!/bin/bash -l

#SBATCH --job-name=wf_expensive

#SBATCH --clusters=wice

#SBATCH --partition=batch_icelake

#SBATCH --account=lp_h_vsc35294

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=8

#SBATCH --mem=8G

#SBATCH --time=12:00:00

#SBATCH --array=0-299%10

#SBATCH --output=/data/leuven/352/vsc35294/windfarm_hpc/full_run_logs/expensive-%A_%a.out

#SBATCH --error=/data/leuven/352/vsc35294/windfarm_hpc/full_run_logs/expensive-%A_%a.err



set -euo pipefail



GENERATOR=/data/leuven/352/vsc35294/windfarm_hpc/final_run_repo/generator

VENV=/data/leuven/352/vsc35294/windfarm_env



module --force purge

module load cluster/wice/batch_icelake

module load Python/3.13.5-GCCcore-14.3.0

source "$VENV/bin/activate"



export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

export PYTHONUNBUFFERED=1



cd "$GENERATOR"



TASK=$SLURM_ARRAY_TASK_ID

GROUP=$((TASK / 50))

PROBLEM_INDEX=$((TASK % 50))



case "$GROUP" in

    0) SCRIPT="run_all_A_instances_qLogNEHVI.py" ;;

    1) SCRIPT="run_all_B_instances_qLogNEHVI.py" ;;

    2) SCRIPT="run_all_C_instances_qLogNEHVI.py" ;;

    3) SCRIPT="run_all_A_instances_qLogNParEGO.py" ;;

    4) SCRIPT="run_all_B_instances_qLogNParEGO.py" ;;

    5) SCRIPT="run_all_C_instances_qLogNParEGO.py" ;;

    *) echo "Invalid group: $GROUP"; exit 1 ;;

esac



echo "Array task: $TASK"

echo "Script: $SCRIPT"

echo "Problem number: $((PROBLEM_INDEX + 1))"

echo "Start: $(date)"



python -u - "$SCRIPT" "$PROBLEM_INDEX" <<'PY'

import sys

from pathlib import Path



filename = sys.argv[1]

problem_index = int(sys.argv[2])



p = Path(filename)

source = p.read_text()



old_loop = "for problem_nr in range(0,nr_of_problems):"

new_loop = f"for problem_nr in [{problem_index}]:"



if old_loop not in source:

    raise RuntimeError(f"Expected loop not found in {filename}")



source = source.replace(old_loop, new_loop, 1)



print(f"Executing {filename}")

print(f"Running only problem {problem_index + 1}")

print("Source file on disk is not modified.")



exec(

    compile(source, str(p), "exec"),

    {

        "__name__": "__main__",

        "__file__": str(p),

        "__package__": None,

    },

)

PY



echo "End: $(date)"

