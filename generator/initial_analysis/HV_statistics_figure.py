from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_FILE = (
    Path(__file__).parent
    / "hypervolume.csv"
)

FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

STATISTICS_OUTPUT_FILE = (
    Path(__file__).parent
    / "hypervolume_class_statistics.csv"
)

# configuration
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


# load HV trajectories
df = pd.read_csv(INPUT_FILE)

required_columns = [
    "class",
    "problem",
    "algorithm",
    "seed",
    "evaluation_budget",
    "hypervolume",
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print(f"Loaded {len(df)} HV trajectory records.")

algorithms = [
    algorithm
    for algorithm in ALGORITHM_ORDER
    if algorithm in df["algorithm"].unique()
]

classes = sorted(df["class"].unique())


# calculate mean HV and 95% CI across 50 instances
statistics = (
    df.groupby(
        ["class", "algorithm", "evaluation_budget"],
        as_index=False
    )["hypervolume"]
    .agg(
        n_instances="count",
        mean="mean",
        std="std"
    )
)

statistics["standard_error"] = (
    statistics["std"] / np.sqrt(statistics["n_instances"])
)

statistics["ci_lower_95"] = (
    statistics["mean"] - 1.96 * statistics["standard_error"]
).clip(lower=0)

statistics["ci_upper_95"] = (
    statistics["mean"] + 1.96 * statistics["standard_error"]
)

statistics.to_csv(STATISTICS_OUTPUT_FILE, index=False)

print(
    "Saved HV convergence statistics to:\n"
    f"{STATISTICS_OUTPUT_FILE}"
)

print("\nNumber of problem instances per curve point:")
print(statistics["n_instances"].value_counts().sort_index())


# plot one HV convergence curve per class
for problem_class in classes:
    class_statistics = statistics[
        statistics["class"] == problem_class
    ]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    for algorithm in algorithms:
        algorithm_statistics = class_statistics[
            class_statistics["algorithm"] == algorithm
        ].sort_values("evaluation_budget")

        x = algorithm_statistics["evaluation_budget"]
        mean_hv = algorithm_statistics["mean"]
        ci_lower = algorithm_statistics["ci_lower_95"]
        ci_upper = algorithm_statistics["ci_upper_95"]

        ax.plot(
            x,
            mean_hv,
            label=ALGORITHM_LABELS[algorithm],
            color=ALGORITHM_COLORS[algorithm],
            linewidth=2
        )

        ax.fill_between(
            x,
            ci_lower,
            ci_upper,
            color=ALGORITHM_COLORS[algorithm],
            alpha=0.18
        )

    ax.set_title(
        f"Hypervolume Convergence: {problem_class}"
    )
    ax.set_xlabel("Number of evaluations")
    ax.set_ylabel("Mean hypervolume")
    ax.set_xlim(0, 500)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)

    ax.legend(
        loc="best",
        frameon=True
    )

    fig.tight_layout()

    figure_output_file = (
        FIGURES_DIR
        / f"hypervolume_{problem_class}.png"
    )

    fig.savefig(
        figure_output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Saved HV convergence plot to:\n"
        f"{figure_output_file}"
    )