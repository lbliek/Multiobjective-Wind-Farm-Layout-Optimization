from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_FILE = Path(__file__).parent / "all_raw_results.csv"

FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Use problem x for every class.
PROBLEM_ID = 1
SEED = 2026

OBJECTIVE_COLUMNS = ["f13", "f2"]

ALGORITHM_ORDER = [
    "random",
    "nsga2",
    "qlognehvi",
    "qlognparego",
]

ALGORITHM_LABELS = {
    "random": "Random Search",
    "nsga2": "NSGA-II",
    "qlognehvi": "qLogNEHVI",
    "qlognparego": "qLogNParEGO",
}

ALGORITHM_COLORS = {
    "random": "#7f7f7f",
    "nsga2": "#1f77b4",
    "qlognehvi": "#ff7f0e",
    "qlognparego": "#2ca02c",
}




def get_non_dominated_points_2d(points):
    """
    Return non-dominated points for a two-objective minimisation problem.
    """
    if len(points) == 0:
        return np.empty((0, 2))

    points = np.unique(points, axis=0)

    # Sort by f13 first, then by f2.
    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    non_dominated = []
    best_f2_so_far = np.inf

    for point in points:
        if point[1] < best_f2_so_far:
            non_dominated.append(point)
            best_f2_so_far = point[1]

    return np.array(non_dominated)


def get_axis_limits(points, margin_ratio=0.10):
    """
    Get axis limits with a margin around a set of 2D points.
    """
    x_min = points[:, 0].min()
    x_max = points[:, 0].max()

    y_min = points[:, 1].min()
    y_max = points[:, 1].max()

    x_range = x_max - x_min
    y_range = y_max - y_min

    # Prevent zero-width axes when there is only one Pareto point.
    if x_range == 0:
        x_margin = max(abs(x_min) * margin_ratio, 1.0)
    else:
        x_margin = x_range * margin_ratio

    if y_range == 0:
        y_margin = max(abs(y_min) * margin_ratio, 0.01)
    else:
        y_margin = y_range * margin_ratio

    return (
        x_min - x_margin,
        x_max + x_margin,
        y_min - y_margin,
        y_max + y_margin,
    )


def plot_pareto_figure(
    problem_class,
    problem_id,
    algorithm_results,
    x_limits,
    y_limits,
    title,
    output_file,
):
    """
    Plot four algorithm-specific Pareto-front subplots.
    """
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 9),
        sharex=True,
        sharey=True,
    )

    axes = axes.flatten()

    for ax, algorithm in zip(axes, ALGORITHM_ORDER):
        result = algorithm_results[algorithm]

        feasible_points = result["feasible_points"]
        pareto_points = result["pareto_points"]

        if len(feasible_points) == 0:
            ax.set_title(ALGORITHM_LABELS[algorithm])
            ax.text(
                0.5,
                0.5,
                "No feasible solutions",
                horizontalalignment="center",
                verticalalignment="center",
                transform=ax.transAxes,
            )
            continue

        # All feasible solutions.
        ax.scatter(
            feasible_points[:, 0],
            feasible_points[:, 1],
            color=ALGORITHM_COLORS[algorithm],
            alpha=0.18,
            s=18,
            label="Feasible solutions",
        )

        # Final non-dominated Pareto-front points.
        ax.plot(
            pareto_points[:, 0],
            pareto_points[:, 1],
            marker="o",
            color=ALGORITHM_COLORS[algorithm],
            linewidth=2.5,
            markersize=5,
            label="Pareto front",
        )

        ax.set_title(ALGORITHM_LABELS[algorithm])
        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    fig.supxlabel("f13 (minimise)", fontsize=12)
    fig.supylabel("f2 (percentage, minimise)", fontsize=12)

    fig.suptitle(
        title,
        fontsize=15,
    )

    fig.tight_layout(rect=[0.03, 0.03, 1, 0.95])

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved figure to: {output_file}")



# Read raw results
df = pd.read_csv(INPUT_FILE)

required_columns = [
    "class",
    "problem",
    "algorithm",
    "seed",
    "feasible",
    "f13",
    "f2",
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df["feasible"] = pd.to_numeric(df["feasible"], errors="raise")
df["f13"] = pd.to_numeric(df["f13"], errors="raise")
df["f2"] = pd.to_numeric(df["f2"], errors="raise")

classes = sorted(df["class"].unique())


# Create overview and zoomed Pareto-front plots
for problem_class in classes:
    instance_df = df[
        (df["class"] == problem_class)
        & (df["problem"] == PROBLEM_ID)
        & (df["seed"] == SEED)
        & (df["feasible"] == 1)
    ].copy()

    if instance_df.empty:
        print(
            f"Warning: no feasible solutions for "
            f"{problem_class}, problem {PROBLEM_ID}."
        )
        continue

    # Store feasible points and Pareto fronts for all algorithms.
    algorithm_results = {}
    all_feasible_points = []
    all_pareto_points = []

    for algorithm in ALGORITHM_ORDER:
        algorithm_df = instance_df[
            instance_df["algorithm"] == algorithm
        ]

        feasible_points = algorithm_df[
            OBJECTIVE_COLUMNS
        ].to_numpy()

        pareto_points = get_non_dominated_points_2d(
            feasible_points
        )

        # Sort for a visually correct line from left to right.
        if len(pareto_points) > 0:
            pareto_points = pareto_points[
                np.argsort(pareto_points[:, 0])
            ]

            all_pareto_points.append(pareto_points)

        if len(feasible_points) > 0:
            all_feasible_points.append(feasible_points)

        algorithm_results[algorithm] = {
            "feasible_points": feasible_points,
            "pareto_points": pareto_points,
        }

    # Axis limits for the overview figure:
    # all feasible points determine the displayed range.
    all_feasible_points = np.vstack(all_feasible_points)

    overview_x_min, overview_x_max, overview_y_min, overview_y_max = (
        get_axis_limits(all_feasible_points)
    )

    overview_output_file = (
        FIGURES_DIR
        / (
            f"pareto_front_overview_"
            f"{problem_class}_problem_{PROBLEM_ID}.png"
        )
    )

    plot_pareto_figure(
        problem_class=problem_class,
        problem_id=PROBLEM_ID,
        algorithm_results=algorithm_results,
        x_limits=(overview_x_min, overview_x_max),
        y_limits=(overview_y_min, overview_y_max),
        title=(
            f"Final Pareto Fronts: {problem_class}, "
            f"Problem {PROBLEM_ID}"
        ),
        output_file=overview_output_file,
    )

    # Axis limits for the zoomed figure:
    # only Pareto-front points determine the displayed range.
    all_pareto_points = np.vstack(all_pareto_points)

    zoom_x_min, zoom_x_max, zoom_y_min, zoom_y_max = (
        get_axis_limits(all_pareto_points)
    )

    zoom_output_file = (
        FIGURES_DIR
        / (
            f"pareto_front_zoomed_"
            f"{problem_class}_problem_{PROBLEM_ID}.png"
        )
    )

    plot_pareto_figure(
        problem_class=problem_class,
        problem_id=PROBLEM_ID,
        algorithm_results=algorithm_results,
        x_limits=(zoom_x_min, zoom_x_max),
        y_limits=(zoom_y_min, zoom_y_max),
        title=(
            f"Zoomed Final Pareto Fronts: {problem_class}, "
            f"Problem {PROBLEM_ID}"
        ),
        output_file=zoom_output_file,
    )