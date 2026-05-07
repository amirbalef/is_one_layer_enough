import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

# ── Configuration ────────────────────────────────────────────────────────────
c_type = "c0"
c_type_config = c_type

model_configs = {}
model_configs["tabpfn_v1"] = [c_type]
model_configs["tabpfn_v2"] = [c_type]
model_configs["tabpfn_v2_5"] = [c_type]
model_configs["tabicl"] = [c_type]
model_configs["limix_2m"] = [c_type]
model_configs["limix_16m"] = [c_type]

display_model_names = get_display_model_names()
benchmarks = ["PMLBmini", "TabArena"]

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}
for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark)
    df, task_id_with_errors = load_results(
        tasks, model_configs,
        results_dir=f'../results/{c_type_config}/{benchmark}/',
        embedding_distances=True,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df = df[~df['dataset'].isin(task_id_with_errors)]
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)
df = pd.concat(dfs, ignore_index=True)

# ── Layer ordering ────────────────────────────────────────────────────────────
embedding_distances_types = ['euclidean', "cosine"]
embedding_distances_on = ["support", "query"]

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

# ── Shared settings ───────────────────────────────────────────────────────────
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

task_types = "binary"
config = c_type
cols = 3
colors = [
    "#2FA4A9",
    "#FF7F0E",
    "#4C9ED9",
    "#D17A22",
    "#1F77B4",
    "#D62728",
]


def add_tabicl_spans(ax):
    ax.axvspan(0, 2.49, color="yellow", alpha=0.1, zorder=-99)
    ax.text(
        x=(0 + 2.49) / 2, y=0.54, s="Column embedder",
        rotation=90, va="center", ha="right",
        transform=ax.get_xaxis_transform(), fontsize=8, alpha=1.0, color="orange",
    )
    ax.axvspan(2.51, 5.5, color="orange", alpha=0.1, zorder=-99)
    ax.text(
        x=(2.51 + 5.5) / 2, y=0.5, s="Row-wise interaction",
        rotation=90, va="center", ha="right",
        transform=ax.get_xaxis_transform(), fontsize=8, alpha=0.7, color="red",
    )


def skip_xtick_labels(ax, model):
    for j, label in enumerate(ax.get_xticklabels()):
        if j % 2 != 0:
            label.set_visible(False)


def save_legend(handles, labels, path, ncol=3):
    unique = {}
    for handle, label in zip(handles, labels):
        if label not in unique:
            unique[label] = handle
    legend_fig = plt.figure()
    legend_fig.legend(
        handles=list(unique.values()),
        labels=list(unique.keys()),
        loc="center", frameon=False, ncol=ncol,
    )
    legend_fig.canvas.draw()
    legend_fig.savefig(path, bbox_inches='tight')
    plt.close()


# ── Plot: Separation gap ──────────────────────────────────────────────────────
def plot_separation_gap():
    plt.rcParams.update(RCPARAMS)
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    for benchmark_name in ["all"] + benchmarks:
        for distances_type in embedding_distances_types:
            f, axs = plt.subplots(
                n_rows, n_cols,
                constrained_layout=True,
                sharey=True if benchmark_name == "all" else False,
                figsize=size,
            )
            axs = axs.flatten()
            handles, labels = [], []

            for i, model in enumerate(model_configs.keys()):
                for m, subset in enumerate(embedding_distances_on):
                    for d, distance in enumerate(["embedding_distances", "feature_distances", "label_distances"]):
                        if d > 0 and model in ["tabpfn_v1", "tabicl"]:
                            continue

                        if benchmark_name == "all":
                            sub_df = df[
                                (df['base_config'] == config) &
                                (df["model"] == model) &
                                (df["embedding_distances_on"] == subset) &
                                (df["embedding_distances_type"] == distances_type) &
                                (df["embedding_distances_part"] == distance)
                            ].copy()
                        else:
                            sub_df = df[
                                (df['benchmark'] == benchmark_name) &
                                (df['base_config'] == config) &
                                (df["model"] == model) &
                                (df["embedding_distances_on"] == subset) &
                                (df["embedding_distances_type"] == distances_type) &
                                (df["embedding_distances_part"] == distance)
                            ].copy()

                        sub_df["diff_distance"] = sub_df["between_class"] - (sub_df["within_class"] + 1e-3)
                        sub_df = sub_df.groupby(["dataset", "embedding_distances_type", "layer"], as_index=False).agg(
                            distance=("diff_distance", "mean")
                        )

                        sub_df = sub_df[sub_df['layer'] != "main"].copy()
                        sub_df['Layers'] = sub_df['layer'].map(order)
                        sub_df['Type'] = sub_df['layer'].map(layer_type)
                        sub_df = sub_df.set_index('Layers').loc[[order[c] for c in order.keys() if c in sub_df['layer'].unique()]].reset_index()

                        line_sorted = sorted([int(x) for x in sub_df['dataset'].unique()], key=lambda x: all_tasks[x]['samples'], reverse=True)
                        label = subset + f' ({["all", "feature", "label"][d]})'

                        sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="distance", color=colors[d * 2 + m],
                                     style="dataset", style_order=line_sorted, markers=True, dashes=False,
                                     linewidth=0.25, markersize=2, alpha=0.1, legend='')
                        sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="distance", markers=True, dashes=False,
                                     markersize=4, linewidth=1.5, legend=True, estimator="mean", errorbar=None,
                                     color=colors[d * 2 + m], label=label)

                        axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
                        axs[i].set_xlabel("")
                        axs[i].set_ylabel("")
                        handles, labels = axs[i].get_legend_handles_labels()

                if model == "tabicl":
                    add_tabicl_spans(axs[i])

                if i == len(model_configs) - 1:
                    if benchmark_name == "all" and distances_type == 'cosine':
                        axs[i].set_ylim(0.0, 0.8)
                    axs[i].get_legend().remove()
                else:
                    axs[i].get_legend().remove()

                skip_xtick_labels(axs[i], model)

            f.supxlabel("Layers (in forward-pass order)")
            f.supylabel("Separation gap")

            is_main = benchmark_name == "all" and distances_type == 'cosine'
            directory = "./results/paper/" + ("" if is_main else "app/c1/")
            os.makedirs(directory, exist_ok=True)
            plt.savefig(f"{directory}/{c_type_config}_separation_gap_{benchmark_name}_{distances_type}.pdf", bbox_inches='tight')
            plt.close()
            save_legend(handles, labels, f"{directory}/{c_type_config}_separation_gap_{benchmark_name}_{distances_type}_legend.pdf")


if __name__ == "__main__":
    plot_separation_gap()
    print("Done.")
