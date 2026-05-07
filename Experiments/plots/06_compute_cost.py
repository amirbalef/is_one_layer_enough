import sys
import os
import pandas as pd

sys.path.append("..")
from exp_utils import get_all_tasks, get_computation_cost, get_display_model_names

# ── Configuration ────────────────────────────────────────────────────────────
c_desc = {
    "c2": " Skipping\n layer $m$",
    "c3": " Repeating\n layer $m$ ",
    "c4": " Swapping\n layers $m$ and $m + 1$",
}

model_configs = {}
model_configs["tabpfn_v1"] = ["c0"] + ["c4_p" + str(i) for i in range(11)]
model_configs["tabpfn_v2"] = ["c0"] + ["c4_p" + str(i) for i in range(11)]
model_configs["tabpfn_v2_5"] = ["c0"] + ["c4_p" + str(i) for i in range(23)]
model_configs["tabicl"] = ["c0"] + ["c4_p" + str(i) for i in range(11)] + ["c4_r" + str(i) for i in range(2)] + ["c4_c" + str(i) for i in range(2)]
model_configs["limix_2m"] = ["c0"] + ["c4_p" + str(i) for i in range(11)]
model_configs["limix_16m"] = ["c0"] + ["c4_p" + str(i) for i in range(11)]

for c_type in ["c2", "c3"]:
    model_configs["tabpfn_v1"] += [c_type + "_p" + str(i) for i in range(12)]
    model_configs["tabpfn_v2"] += [c_type + "_p" + str(i) for i in range(12)]
    model_configs["tabpfn_v2_5"] += [c_type + "_p" + str(i) for i in range(24)]
    model_configs["tabicl"] += [c_type + "_p" + str(i) for i in range(12)] + [c_type + "_r" + str(i) for i in range(3)] + [c_type + "_c" + str(i) for i in range(3)]
    model_configs["limix_2m"] += [c_type + "_p" + str(i) for i in range(12)]
    model_configs["limix_16m"] += [c_type + "_p" + str(i) for i in range(12)]

display_model_names = get_display_model_names()
benchmarks = ["PMLBmini", "TabArena"]

# ── Load computation cost data ────────────────────────────────────────────────
dfs = []
all_tasks = {}

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark)
    df, task_id_with_errors = get_computation_cost(
        tasks, model_configs,
        results_dir=f'../results/{benchmark}/',
        layerwise_probing=False,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df = df[~df['dataset'].isin(task_id_with_errors)]
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)

# c1 probing experiments
model_configs_c1 = {k: ["c1"] for k in model_configs.keys()}

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark)
    df, task_id_with_errors = get_computation_cost(
        tasks, model_configs_c1,
        results_dir=f'../results/c1/{benchmark}/',
        layerwise_probing=False,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df = df[~df['dataset'].isin(task_id_with_errors)]
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)

df = pd.concat(dfs, ignore_index=True)

# ── Aggregate ─────────────────────────────────────────────────────────────────
df = df.copy()
df["gpu_s"] = df["gpu_s"].fillna(0.0)

agg = (
    df
    .groupby(["benchmark", "model"], as_index=False)
    .agg(
        cpu_hours=("cpu_s", lambda x: x.sum() / 3600),
        gpu_hours=("gpu_s", lambda x: x.sum() / 3600),
    )
)

agg["cpu_hours"] = agg["cpu_hours"].round(2)
agg["gpu_hours"] = agg["gpu_hours"].round(2)

print(agg.to_string(index=False))

# ── LaTeX table ───────────────────────────────────────────────────────────────
latex_table = agg.to_latex(
    index=False,
    column_format="llrr",
    caption="Total CPU and GPU hours per benchmark and model",
    label="tab:compute_budget",
    float_format="%.2f",
)
print(latex_table)


if __name__ == "__main__":
    pass
