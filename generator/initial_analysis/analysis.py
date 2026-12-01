from pathlib import Path
import re
import pandas as pd


RESULTS_DIR = Path(__file__).parent / "results"
OUTPUT_FILE = Path(__file__).parent / "all_raw_results.csv"

# Retrieve information from whose format like：
# nsga2_classA_problem_1_seed_2026.csv
# qlognehvi_classB_problem_25_seed_2026.csv
FILENAME_PATTERN = re.compile(
    r"^(?P<algorithm>.+?)_"
    r"(?P<class>class[A-Za-z0-9]+)_"
    r"problem_(?P<problem>\d+)_"
    r"seed_(?P<seed>\d+)\.csv$"
)

all_data = []
unmatched_files = []

for file_path in sorted(RESULTS_DIR.glob("*.csv")):
    match = FILENAME_PATTERN.match(file_path.name)

    if match is None:
        unmatched_files.append(file_path.name)
        continue

    metadata = match.groupdict()

    df = pd.read_csv(file_path)

    # Retrieve information as columns
    df.insert(0, "class", metadata["class"])
    df.insert(1, "problem", int(metadata["problem"]))
    df.insert(2, "algorithm", metadata["algorithm"])
    df.insert(3, "seed", int(metadata["seed"]))

    all_data.append(df)

if unmatched_files:
    print("file names does not match：")
    for name in unmatched_files:
        print(f"  - {name}")

if not all_data:
    raise RuntimeError(f"No available CSV can be found in {RESULTS_DIR}")

combined_df = pd.concat(all_data, ignore_index=True)


combined_df = combined_df.sort_values(
    by=["class", "problem", "algorithm", "seed", "eval_id"]
).reset_index(drop=True)

combined_df.to_csv(OUTPUT_FILE, index=False)

print(f"Loaded {len(all_data)} CSV files")
print(f"Total {len(combined_df)} rows。")
print(f"Saved to：{OUTPUT_FILE}")
print("\nNumber of files in every class and algorithm")
print(
    combined_df[["class", "problem", "algorithm", "seed"]]
    .drop_duplicates()
    .groupby(["class", "algorithm"])
    .size()
)


