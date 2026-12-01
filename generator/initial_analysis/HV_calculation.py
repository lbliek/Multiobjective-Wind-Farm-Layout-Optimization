from pathlib import Path
import numpy as np
import pandas as pd


# Settings
INPUT_FILE = Path(__file__).parent / "all_raw_results.csv"

# f13 is normalised using one shared min/max for all instances of three class.
TRAJECTORY_OUTPUT_FILE = (
    Path(__file__).parent
    / "hypervolume.csv"
)

FINAL_HV_OUTPUT_FILE = (
    Path(__file__).parent
    / "final_hypervolume_summary_normalised_f13.csv"
)

BOUNDS_OUTPUT_FILE = (
    Path(__file__).parent
    / "normalisation_bounds.csv"
)

# Both objectives are minimised.
OBJECTIVE_COLUMNS = ["f13", "f2"]

# f13 receives min-max normalisation.
NORMALISE_COLUMNS = ["f13"]

# f2 is already a percentage in [0, 1], so retain its raw value.
FIXED_SCALE_COLUMNS = ["f2"]

GROUP_COLUMNS = ["class", "problem", "algorithm", "seed"]

N_EVALUATIONS = 500
EVALUATION_STEP = 5

# After transforming f13 to [0, 1] and retaining f2 in [0, 1].
REFERENCE_POINT = np.array([1.1, 1.1])



# Helper functions
def get_non_dominated_points_2d(points):
    """
    Return the non-dominated points for a two-objective
    minimisation problem.
    """
    if len(points) == 0:
        return np.empty((0, 2))

    # Remove duplicated objective vectors.
    points = np.unique(points, axis=0)

    # Sort first by f13 and then by f2.
    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    non_dominated = []
    best_f2_so_far = np.inf

    for point in points:
        # This point is non-dominated if it improves f2
        # compared with all previously encountered points.
        if point[1] < best_f2_so_far:
            non_dominated.append(point)
            best_f2_so_far = point[1]

    return np.array(non_dominated)


def calculate_hypervolume_2d(points, reference_point):
    """
    Calculate two-dimensional hypervolume for a minimisation problem.

    points must contain feasible points only and have columns:
        [normalised f13, original f2].
    """
    if len(points) == 0:
        return 0.0

    front = get_non_dominated_points_2d(points)

    hypervolume = 0.0
    previous_f2 = reference_point[1]

    for f13, f2 in front:
        width = reference_point[0] - f13
        height = previous_f2 - f2

        if width > 0 and height > 0:
            hypervolume += width * height

        previous_f2 = min(previous_f2, f2)

    return hypervolume


# Read and validate data
df = pd.read_csv(INPUT_FILE)

required_columns = (
    GROUP_COLUMNS
    + ["eval_id", "feasible"]
    + OBJECTIVE_COLUMNS
)

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns in {INPUT_FILE.name}: {missing_columns}"
    )

df["feasible"] = pd.to_numeric(df["feasible"], errors="raise")

for objective in OBJECTIVE_COLUMNS:
    df[objective] = pd.to_numeric(df[objective], errors="raise")

#######################       f13 ---> -1/f13     ###########################

# # Transform f13 before calculating normalisation bounds and HV.
if (df["f13"] == 0).any():
    raise ValueError("f13 contains zero, so -1/f13 cannot be calculated.")

df["f13"] = -1.0 / df["f13"]

############################################################################

unexpected_feasible_values = set(df["feasible"].unique()) - {0, 1}

if unexpected_feasible_values:
    raise ValueError(
        f"Unexpected feasible values: {unexpected_feasible_values}. "
        "Expected only 0 and 1."
    )

print(f"Loaded {len(df)} evaluation records.")



# Determinef13 normalisation bounds
# Global f13 normalisation bounds across all instances.
objective_min = df[NORMALISE_COLUMNS].min()
objective_max = df[NORMALISE_COLUMNS].max()
objective_range = objective_max - objective_min

if (objective_range == 0).any():
    zero_range_objectives = objective_range[
        objective_range == 0
    ].index.tolist()
    raise ValueError(f"Zero range for {zero_range_objectives}.")

bounds_df = pd.DataFrame([{
    "f13_min": objective_min["f13"],
    "f13_max": objective_max["f13"],
}])

print("\nf13 normalisation bounds:")
print(bounds_df.to_string(index=False))



# Calculate hypervolume trajectories
trajectory_records = []

for (problem_class, problem_id), problem_df in df.groupby(
    ["class", "problem"],
    sort=True
):
    print(f"Processing {problem_class}, problem {problem_id}...")

    # Calculate one HV trajectory for each algorithm run.
    for run_key, run_df in problem_df.groupby(
        GROUP_COLUMNS,
        sort=True
    ):
        run_class, run_problem, algorithm, seed = run_key

        run_df = run_df.sort_values("eval_id").reset_index(drop=True)

        if len(run_df) != N_EVALUATIONS:
            raise ValueError(
                f"{run_class}, problem {run_problem}, "
                f"{algorithm}, seed {seed}: "
                f"expected {N_EVALUATIONS} evaluations, "
                f"but found {len(run_df)}."
            )

        if run_df["eval_id"].nunique() != N_EVALUATIONS:
            raise ValueError(
                f"{run_class}, problem {run_problem}, "
                f"{algorithm}, seed {seed}: "
                "eval_id values are not unique."
            )

        # Transform objectives used for HV:
        # f13: min-max normalisation;
        # f2: unchanged percentage in [0, 1].
        transformed_objectives = run_df[OBJECTIVE_COLUMNS].copy()

        transformed_objectives[NORMALISE_COLUMNS] = (
            run_df[NORMALISE_COLUMNS] - objective_min
        ) / objective_range

        # Check transformed f13 lies in [0, 1].
        if (
            (transformed_objectives[NORMALISE_COLUMNS] < -1e-10)
            .any()
            .any()
            or (
                transformed_objectives[NORMALISE_COLUMNS] > 1 + 1e-10
            )
            .any()
            .any()
        ):
            raise ValueError(
                f"Normalisation error in {run_class}, "
                f"problem {run_problem}, {algorithm}."
            )

        # Check f2 is indeed already in [0, 1].
        if (
            (transformed_objectives[FIXED_SCALE_COLUMNS] < -1e-10)
            .any()
            .any()
            or (
                transformed_objectives[FIXED_SCALE_COLUMNS] > 1 + 1e-10
            )
            .any()
            .any()
        ):
            raise ValueError(
                f"f2 is outside [0, 1] in {run_class}, "
                f"problem {run_problem}, {algorithm}."
            )

        # Calculate HV at 5, 10, ..., 500 evaluations.
        for evaluation_budget in range(
            EVALUATION_STEP,
            N_EVALUATIONS + 1,
            EVALUATION_STEP
        ):
            observed_objectives = transformed_objectives.iloc[
                :evaluation_budget
            ]

            observed_feasible = (
                run_df.iloc[:evaluation_budget]["feasible"] == 1
            )

            # Only feasible points may contribute to HV.
            feasible_points = observed_objectives.loc[
                observed_feasible
            ].to_numpy()

            if len(feasible_points) == 0:
                hypervolume = 0.0
                n_feasible = 0
                n_non_dominated = 0

            else:
                non_dominated_points = get_non_dominated_points_2d(
                    feasible_points
                )

                hypervolume = calculate_hypervolume_2d(
                    non_dominated_points,
                    REFERENCE_POINT
                )

                n_feasible = len(feasible_points)
                n_non_dominated = len(non_dominated_points)

            trajectory_records.append(
                {
                    "class": run_class,
                    "problem": run_problem,
                    "algorithm": algorithm,
                    "seed": seed,
                    "evaluation_budget": evaluation_budget,
                    "hypervolume": hypervolume,
                    "n_feasible_so_far": n_feasible,
                    "n_non_dominated_so_far": n_non_dominated,
                }
            )


# Save results
trajectory_df = pd.DataFrame(trajectory_records)

expected_trajectory_rows = (
    3 * 50 * 4 * (N_EVALUATIONS // EVALUATION_STEP)
)

print(f"\nHV trajectory rows: {len(trajectory_df)}")

if len(trajectory_df) != expected_trajectory_rows:
    print(
        f"Warning: expected {expected_trajectory_rows} trajectory rows."
    )

# Full HV trajectories: 60,000 rows.
trajectory_df.to_csv(TRAJECTORY_OUTPUT_FILE, index=False)

# Final HV at 500 evaluations: 600 rows.
final_hv_df = trajectory_df[
    trajectory_df["evaluation_budget"] == N_EVALUATIONS
].copy()

# final_hv_df.to_csv(FINAL_HV_OUTPUT_FILE, index=False)

bounds_df.to_csv(BOUNDS_OUTPUT_FILE, index=False)

print(f"\nSaved HV trajectories to:\n{TRAJECTORY_OUTPUT_FILE}")
# print(f"\nSaved final HV values to:\n{FINAL_HV_OUTPUT_FILE}")
print(f"\nSaved normalisation bounds to:\n{BOUNDS_OUTPUT_FILE}")

print("\nPreview of final HV values:")
print(
    final_hv_df[
        ["class", "problem", "algorithm", "seed", "hypervolume"]
    ].head(10)
)