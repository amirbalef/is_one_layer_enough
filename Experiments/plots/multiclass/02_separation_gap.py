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
model_configs["tabpfn_v1"] = [c_type]
model_configs["tabpfn_v2"] = [c_type]
model_configs["tabpfn_v2_5"] = [c_type]
model_configs["tabicl"] = [c_type]
model_configs["limix_2m"] = [c_type]
model_configs["limix_16m"] = [c_type]

display_model_names = get_display_model_names()
benchmarks = ["TabArena"]

# ── Layer ordering ─────────────────────────────────────────────────────────────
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

embedding_distances_types = ['euclidean', "cosine"]
embedding_distances_on = ["support", "query"]

RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 15,
    "font.size": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.titlesize": 10,
    "figure.labelsize": 15,
    "figure.dpi": 600,
}

colors = [
    "#2FA4A9",
    "#FF7F0E",
    "#4C9ED9",
    "#D17A22",
    "#1F77B4",
    "#D62728",
]

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark, task_type="multiclass")
    df, task_id_with_errors = load_results(
        tasks, model_configs,
        results_dir=f'../../results/multiclass/{benchmark}/',
        raw_predictions=True,
        embedding_distances=True,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df = df[~df['dataset'].isin(task_id_with_errors)]
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)

df = pd.concat(dfs, ignore_index=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def skip_xtick_labels(ax, model):
    step = 3 if model == "tabpfn_v2_5" else 2
    for j, label in enumerate(ax.get_xticklabels()):
        if j % step != 0:
            label.set_visible(False)


def add_tabicl_spans(ax):
    ax.axvspan(0, 2.49, color="yellow", alpha=0.1, zorder=-99)
    ax.text(x=(0 + 2.49) / 2, y=0.54, s="Column embedder",
            rotation=90, va="center", ha="right",
            transform=ax.get_xaxis_transform(), fontsize=8, alpha=1.0, color="orange")
    ax.axvspan(2.51, 5.5, color="orange", alpha=0.1, zorder=-99)
    ax.text(x=(2.51 + 5.5) / 2, y=0.5, s="Row-wise interaction",
            rotation=90, va="center", ha="right",
            transform=ax.get_xaxis_transform(), fontsize=8, alpha=0.7, color="red")


# ── Plot: separation gap ──────────────────────────────────────────────────────
def plot_separation_gap():
    plt.rcParams.update(RCPARAMS)

    cols = 3
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    directory = "../results/paper/multiclass/"
    os.makedirs(directory, exist_ok=True)

    for benchmark_name in benchmarks:
        for distances_type in embedding_distances_types:
            f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True,
                                  sharey=(benchmark_name == "all"), figsize=size)
            axs = axs.flatten()

            handles, labels = [], []

            for i, model in enumerate(model_configs.keys()):
                for m, subset in enumerate(embedding_distances_on):
                    for d, distance in enumerate(["embedding_distances",
                                                   "feature_distances",
                                                   "label_distances"]):
                        if d > 0 and model in ["tabpfn_v1", "tabicl"]:
                            continue

                        sub_df = df[
                            (df['benchmark'] == benchmark_name) &
                            (df['base_config'] == config) &
                            (df["model"] == model) &
                            (df["embedding_distances_on"] == subset) &
                            (df["embedding_distances_type"] == distances_type) &
                            (df["embedding_distances_part"] == distance)
                        ].copy()

                        sub_df["diff_distance"] = (
                            sub_df["between_class"] - (sub_df["within_class"] + 1e-3)
                        )
                        sub_df = sub_df.groupby(
                            ["dataset", "embedding_distances_type", "layer"],
                            as_index=False
                        ).agg(distance=("diff_distance", "mean"))

                        sub_df = sub_df[sub_df['layer'] != "main"].copy()
                        sub_df['Layers'] = sub_df['layer'].map(order)
                        sub_df = sub_df.set_index('Layers').loc[
                            [order[c] for c in order.keys() if c in sub_df['layer'].unique()]
                        ].reset_index()

                        line_sorted = sorted(
                            [int(x) for x in sub_df['dataset'].unique()],
                            key=lambda x: all_tasks[x]['samples'], reverse=True
                        )
                        label = subset + f' ({["all", "feature", "label"][d]})'
                        color = colors[d * 2 + m]

                        sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="distance",
                                     color=color, style="dataset", style_order=line_sorted,
                                     markers=True, dashes=False, linewidth=0.25,
                                     markersize=2, alpha=0.1, legend='')
                        sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="distance",
                                     markers=True, dashes=False, markersize=4, linewidth=1.5,
                                     legend=True, estimator="mean", errorbar=None,
                                     color=color, label=label)

                        axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
                        axs[i].set_xlabel("")
                        axs[i].set_ylabel("")
                        handles, labels = axs[i].get_legend_handles_labels()

                if model == "tabicl":
                    add_tabicl_spans(axs[i])

                axs[i].get_legend().remove()
                skip_xtick_labels(axs[i], model)

            f.supxlabel("Layers (in forward-pass order)")
            f.supylabel("Separation gap")

            plt.savefig(
                f"{directory}/{config}_separation_gap_{benchmark_name}_{distances_type}.pdf",
                bbox_inches='tight'
            )
            plt.close()

            # Legend figure
            unique = {}
            for h, l in zip(handles, labels):
                if l not in unique:
                    unique[l] = h
            legend_fig = plt.figure()
            legend_fig.legend(handles=list(unique.values()), labels=list(unique.keys()),
                              loc="center", frameon=False, ncol=3)
            legend_fig.canvas.draw()
            legend_fig.savefig(
                f"{directory}/{config}_separation_gap_{benchmark_name}_{distances_type}_legend.pdf",
                bbox_inches='tight'
            )
            plt.close()


if __name__ == "__main__":
    plot_separation_gap()
    print("Done.")
