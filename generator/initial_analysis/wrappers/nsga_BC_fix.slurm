#!/bin/bash -l

#SBATCH --job-name=wf_nsga_BC

#SBATCH --clusters=wice

#SBATCH --partition=batch_icelake

#SBATCH --account=lp_h_vsc35294

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=8

#SBATCH --mem=24G

#SBATCH --time=01:00:00

#SBATCH --output=/data/leuven/352/vsc35294/windfarm_hpc/full_run_logs/%x-%j.out

#SBATCH --error=/data/leuven/352/vsc35294/windfarm_hpc/full_run_logs/%x-%j.err



set -euo pipefail



GENERATOR=/data/leuven/352/vsc35294/windfarm_hpc/final_run_repo/generator

VENV=/data/leuven/352/vsc35294/windfarm_env



module --force purge

module load cluster/wice/batch_icelake

module load Python/3.13.5-GCCcore-14.3.0

source "$VENV/bin/activate"



cd "$GENERATOR"



python -u - <<'PY'

from pathlib import Path



for filename in [

    "run_all_B_instances_NSGA2.py",

    "run_all_C_instances_NSGA2.py",

]:

    print(f"\nSTART {filename}")



    p = Path(filename)

    source = p.read_text()



    if "nr_of_problems = 3" not in source:

        raise RuntimeError(f"Expected nr_of_problems = 3 not found in {filename}")



    source = source.replace("nr_of_problems = 3", "nr_of_problems = 50", 1)



    exec(

        compile(source, str(p), "exec"),

        {

            "__name__": "__main__",

            "__file__": str(p),

            "__package__": None,

        },

    )



    print(f"FINISHED {filename}")

PY

