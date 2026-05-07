import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

# ── Configuration ─────────────────────────────────────────────────────────────
c_type = "c0"
config = c_type

model_configs = {}
model_configs["tabpfn_v2"] = ["c0"]
model_configs["tabpfn_v2_5"] = ["c0"]
model_configs["limix_2m"] = ["c0"]
model_configs["limix_16m"] = ["c0"]

display_model_names = get_display_model_names()
benchmarks = ["TabArena"]

# ── Layer ordering ─────────────────────────────────────────────────────────────
probings = ['decoder', "finetuned_decoder"]

order = {}
layer_type = {}
for i in range(3):
    order[f"layer_{i}_col"] = f"$C_{i+1}$"
    layer_type[f"layer_{i}_col"] = "Column embedder"
for i in range(3):
    order[f"layer_{i}_row"] = f"$R_{i+1}$"
    layer_type[f"layer_{i}_row"] = "Row interactor"
for i in range(24):
    order[f"layer_{i}"] = f"${i+1}$"
    layer_type[f"layer_{i}"] = "ICL predictor"
for i in range(12):
    order[f"layer_{i}_predictor"] = f"${i+1}$"
    layer_type[f"layer_{i}_predictor"] = "ICL predictor"

RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 10,
    "font.size": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.titlesize": 10,
    "figure.dpi": 600,
}

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark, task_type="regression")
    df, task_id_with_errors = load_results(
        tasks, model_configs,
        results_dir=f'../../results/reg_c0/{benchmark}/',
        raw_predictions=True,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)

df = pd.concat(dfs, ignore_index=True)


# ── Normalize metrics per dataset ─────────────────────────────────────────────
def normalize_per_dataset(group):
    group = group.copy()
    group["rmse_n"] = (group["rmse"].max() - group["rmse"]) / (group["rmse"].max() - group["rmse"].min())
    min_r2, max_r2 = group["r2"].min(), group["r2"].max()
    group["r2_n"] = (group["r2"] - min_r2) / (max_r2 - min_r2)
    group["spearman_n"] = (group["spearman"] + 1) / 2
    return group


df = df.groupby(["dataset", "model"], group_keys=False).apply(normalize_per_dataset)


# ── Plot: early exit ──────────────────────────────────────────────────────────
def plot_early_exit():
    plt.rcParams.update(RCPARAMS)

    task_types = "regression"
    metrics = ["spearman_n", "rmse_n"]
    colors = ["#0072B2", "#D55E00", "#005E00"]

    cols = 2
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    directory = "../results/paper/regression/"
    os.makedirs(directory, exist_ok=True)

    for benchmark_name in benchmarks:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True,
                              sharey=True, figsize=size)
        axs = axs.flatten() if n_cols > 1 else [axs]

        handles, labels = [], []

        for i, model in enumerate(model_configs.keys()):
            for metric in metrics:
                for m, probing in enumerate(probings):
                    sub_df = df[
                        df['dataset'].isin(df['dataset'].unique()) &
                        (df['benchmark'] == benchmark_name) &
                        (df['base_config'] == config) &
                        (df["task_type"] == task_types) &
                        (df["model"] == model)
                    ].copy()

                    sub_df = sub_df.groupby(
                        ["dataset", "probing", "layer"], as_index=False
                    ).agg(relative_score=(metric, "mean"))

                    sub_df_main = sub_df[
                        (sub_df['layer'] == "main") & (sub_df["probing"] == "decoder")
                    ].copy()

                    sub_df = sub_df[sub_df["probing"] == probing]
                    sub_df = sub_df[sub_df['layer'] != "main"].copy()
                    sub_df['Layers'] = sub_df['layer'].map(order)

                    sub_df_main["relative_score_clip"] = sub_df_main["relative_score"]
                    merged = sub_df.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
                    merged['relative_score'] = merged['relative_score'] / merged['relative_score_clip']
                    merged['relative_score_main'] = merged['relative_score_main'] / merged['relative_score_clip']
                    sub_df = merged

                    sub_df = sub_df.set_index('Layers').loc[
                        [order[c] for c in order.keys() if c in sub_df['layer'].unique()]
                    ].reset_index()

                    line_sorted = sorted(
                        [int(x) for x in sub_df['dataset'].unique()],
                        key=lambda x: all_tasks[x]['samples'], reverse=True
                    )

                    if metric in ("r2_n", "spearman_n"):
                        linestyle = "-"
                        display_name = (
                            "Original decoder (Spearman's rank correlation)"
                            if probing == "decoder"
                            else "Individual decoder (Spearman's rank correlation)"
                        )
                        full_model_display = "Full model (Spearman's rank correlation)"
                    else:
                        linestyle = "--"
                        display_name = (
                            "Original decoder (-RMSE)"
                            if probing == "decoder"
                            else "Individual decoder (-RMSE)"
                        )
                        full_model_display = "Full model (-RMSE)"

                    sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score",
                                 linestyle=linestyle, color=colors[m], style="dataset",
                                 style_order=line_sorted, markers=True, dashes=False,
                                 linewidth=0.25, markersize=2, alpha=0.1, legend='')
                    sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score",
                                 linestyle=linestyle, markers=True, dashes=False,
                                 markersize=4, linewidth=1.5, legend=True,
                                 estimator="mean", errorbar=None,
                                 color=colors[m], label=display_name)
                    axs[i].axhline(
                        y=sub_df["relative_score_main"].mean(),
                        color='black', linestyle=linestyle,
                        linewidth=0.5, label=full_model_display, zorder=0
                    )

                    axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
                    axs[i].set_xlabel("")
                    axs[i].set_ylabel("")
                    handles, labels = axs[i].get_legend_handles_labels()

            if i == len(model_configs) - 1:
                axs[i].set_ylim(0.2, 1.05)
                axs[i].get_legend().remove()
            else:
                axs[i].get_legend().remove()

            step = 3 if model == "tabpfn_v2_5" else 2
            for j, label in enumerate(axs[i].get_xticklabels()):
                if j % step != 0:
                    label.set_visible(False)

        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Normalized performance")

        plt.savefig(f"{directory}/{config}_early_exit_{benchmark_name}.pdf", bbox_inches='tight')
        plt.close()

        # Save legend
        unique = {}
        for h, l in zip(handles, labels):
            if l not in unique:
                unique[l] = h
        legend_fig = plt.figure()
        legend_fig.legend(handles=list(unique.values()), labels=list(unique.keys()),
                          loc="center", frameon=False, ncol=3)
        legend_fig.canvas.draw()
        legend_fig.savefig(f"{directory}/{config}_early_exit_{benchmark_name}_legend.pdf",
                           bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    plot_early_exit()
    print("Done.")
