from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_FILE = Path(__file__).parent / "all_raw_results.csv"

# all 600 results of feasibility rate
SUMMARY_OUTPUT_FILE = (
    Path(__file__).parent / "feasibility_rate_summary.csv"
)

# statistics of 12 class × algorithm 
STATISTICS_OUTPUT_FILE = (
    Path(__file__).parent / "feasibility_rate_statistics.csv"
)

FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# calculate feasibility rate for every run
df = pd.read_csv(INPUT_FILE)

group_columns = ["class", "problem", "algorithm", "seed"]

# feasible: 1 = feasible, 0 = infeasible
df["feasible"] = pd.to_numeric(df["feasible"], errors="raise")

unexpected_values = set(df["feasible"].dropna().unique()) - {0, 1}
if unexpected_values:
    raise ValueError(
        f"Unexpected values in feasible column: {unexpected_values}. "
        "Expected only 0 and 1."
    )

summary = (
    df.groupby(group_columns, as_index=False)
    .agg(
        feasible_count=("feasible", "sum"),
        n_evaluations=("eval_id", "nunique")
    )
)

summary["feasibility_rate"] = (
    summary["feasible_count"] / summary["n_evaluations"]
)

print(f"Number of runs: {len(summary)}")

if len(summary) != 600:
    print("Warning: Expected 600 runs. Please check missing files.")

print("\nNumber of evaluations per run:")
print(summary["n_evaluations"].value_counts().sort_index())

if not (summary["n_evaluations"] == 500).all():
    print("\nWarning: Not every run has exactly 500 evaluations.")
    print(
        summary.loc[
            summary["n_evaluations"] != 500,
            group_columns + ["n_evaluations"]
        ]
    )

summary_output = summary[group_columns + ["feasibility_rate"]]
summary_output.to_csv(SUMMARY_OUTPUT_FILE, index=False)

print(f"\nRun-level results saved to: {SUMMARY_OUTPUT_FILE}")

# calculate statistics across the 50 instances
statistics = (
    summary.groupby(["class", "algorithm"])["feasibility_rate"]
    .agg(
        n_instances="count",
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max"
    )
    .reset_index()
)

# Approximate 95% confidence interval for the mean
statistics["standard_error"] = (
    statistics["std"] / np.sqrt(statistics["n_instances"])
)

statistics["ci_lower_95"] = (
    statistics["mean"] - 1.96 * statistics["standard_error"]
).clip(lower=0)

statistics["ci_upper_95"] = (
    statistics["mean"] + 1.96 * statistics["standard_error"]
).clip(upper=1)


statistics = statistics.sort_values(
    ["class", "mean"],
    ascending=[True, False]
)

statistics.to_csv(STATISTICS_OUTPUT_FILE, index=False)

print(f"Statistics saved to: {STATISTICS_OUTPUT_FILE}")
print("\nFeasibility-rate statistics:")
print(statistics.to_string(index=False))

# plot boxplots with individual instance results

classes = sorted(summary["class"].unique())
algorithms = sorted(summary["algorithm"].unique())

fig, axes = plt.subplots(
    1,
    len(classes),
    figsize=(6 * len(classes), 6),
    sharey=True
)


if len(classes) == 1:
    axes = [axes]

rng = np.random.default_rng(2026)

for ax, problem_class in zip(axes, classes):
    class_data = summary[summary["class"] == problem_class]

    values_per_algorithm = [
        class_data.loc[
            class_data["algorithm"] == algorithm,
            "feasibility_rate"
        ].to_numpy()
        for algorithm in algorithms
    ]

    boxplot = ax.boxplot(
        values_per_algorithm,
        labels=algorithms,
        patch_artist=True,
        widths=0.6,
        medianprops={"color": "black", "linewidth": 2}
    )

    for box in boxplot["boxes"]:
        box.set(facecolor="#9ecae1", alpha=0.8)

    for i, values in enumerate(values_per_algorithm, start=1):
        jitter = rng.normal(loc=0, scale=0.05, size=len(values))
        ax.scatter(
            np.full(len(values), i) + jitter,
            values,
            color="#08519c",
            alpha=0.55,
            s=22,
            zorder=3
        )

    ax.set_title(problem_class)
    ax.set_xlabel("Algorithm")
    ax.set_ylim(-0.03, 1.03)
    ax.tick_params(axis="x", rotation=35)

axes[0].set_ylabel("Feasibility rate")

fig.suptitle(
    "Distribution of Feasibility Rates Across Problem Instances",
    fontsize=14,
    y=1.02
)

fig.tight_layout()

boxplot_file = FIGURES_DIR / "feasibility_rate_boxplots.png"
fig.savefig(boxplot_file, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Boxplot saved to: {boxplot_file}")

