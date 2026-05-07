import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import SymmetricalLogLocator, MaxNLocator

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

# ── Configuration ────────────────────────────────────────────────────────────
c_type = "c0"

model_configs = {}
model_configs["tabpfn_v1"] = ["c0"]
model_configs["tabpfn_v2"] = ["c0"]
model_configs["tabpfn_v2_5"] = ["c0"]
model_configs["tabicl"] = ["c0"]
model_configs["limix_2m"] = ["c0"]
model_configs["limix_16m"] = ["c0"]

display_model_names = get_display_model_names()
benchmarks = ["PMLBmini", "TabArena"]

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}
for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark)
    df, task_id_with_errors = load_results(tasks, model_configs, results_dir=f'../results/{benchmark}/')
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df = df[~df['dataset'].isin(task_id_with_errors)]
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)
df = pd.concat(dfs, ignore_index=True)

# ── Layer ordering ────────────────────────────────────────────────────────────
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

# ── Shared plot settings ──────────────────────────────────────────────────────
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
colors = ["#0072B2", "#D55E00"]
config = c_type
cols = 3


def add_tabicl_spans(ax):
    ax.axvspan(0, 2.49, color="yellow", alpha=0.1, zorder=-99)
    ax.text(
        x=(0 + 2.49) / 2, y=0.48, s="Column embedder",
        rotation=90, va="center", ha="right",
        transform=ax.get_xaxis_transform(), fontsize=8, alpha=1.0, color="orange",
    )
    ax.axvspan(2.51, 5.5, color="orange", alpha=0.1, zorder=-99)
    ax.text(
        x=(2.51 + 5.5) / 2, y=0.5, s="Row-wise interaction",
        rotation=90, va="center", ha="right",
        transform=ax.get_xaxis_transform(), fontsize=8, alpha=0.7, color="red",
    )


def skip_xtick_labels(ax, model, step_override=None):
    for j, label in enumerate(ax.get_xticklabels()):
        step = step_override or (3 if model == "tabpfn_v2_5" else 2)
        if j % step != 0:
            label.set_visible(False)


def save_legend(handles, labels, path):
    unique = {}
    for handle, label in zip(handles, labels):
        if label not in unique:
            unique[label] = handle
    legend_fig = plt.figure()
    legend_fig.legend(
        handles=list(unique.values()),
        labels=list(unique.keys()),
        loc="center", frameon=False, ncol=8,
    )
    legend_fig.canvas.draw()
    legend_fig.savefig(path, bbox_inches='tight')
    plt.close()


# ── Plot 1: ROC-AUC early exit ────────────────────────────────────────────────
def plot_early_exit_roc_auc():
    plt.rcParams.update(RCPARAMS)
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)
    metric = "roc_auc"

    for benchmark_name in ["all"] + benchmarks:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True, sharey=True, figsize=size)
        axs = axs.flatten() if n_cols > 1 else [axs]
        handles, labels = [], []

        for i, model in enumerate(model_configs.keys()):
            for m, probing in enumerate(probings):
                display_name = "Original decoder" if probing == "decoder" else "Individual decoder"
                if benchmark_name == "all":
                    sub_df = df[(df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()
                else:
                    sub_df = df[(df['benchmark'] == benchmark_name) & (df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()

                sub_df = sub_df.groupby(["dataset", "probing", "layer"], as_index=False).agg(relative_score=(metric, "mean"))
                sub_df_main = sub_df[(sub_df['layer'] == "main") & (sub_df["probing"] == "decoder")].copy()
                sub_df = sub_df[sub_df["probing"] == probing]
                sub_df = sub_df[sub_df['layer'] != "main"].copy()
                sub_df['Layers'] = sub_df['layer'].map(order)
                sub_df['Type'] = sub_df['layer'].map(layer_type)

                sub_df_main["relative_score_clip"] = sub_df_main["relative_score"].clip(lower=0.5)
                merged = sub_df.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
                merged['relative_score'] = merged['relative_score'] / merged['relative_score_clip']
                merged['relative_score_main'] = merged['relative_score_main'] / merged['relative_score_clip']
                sub_df = merged

                sub_df = sub_df.set_index('Layers').loc[[order[c] for c in order.keys() if c in sub_df['layer'].unique()]].reset_index()
                line_sorted = sorted([int(x) for x in sub_df['dataset'].unique()], key=lambda x: all_tasks[x]['samples'], reverse=True)

                sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", color=colors[m],
                             style="dataset", style_order=line_sorted, markers=True, dashes=False,
                             linewidth=0.25, markersize=2, alpha=0.1, legend='')
                sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", markers=True,
                             dashes=False, markersize=4, linewidth=1.5, legend=True, estimator="mean",
                             errorbar=None, color=colors[m], label=display_name)
                axs[i].axhline(y=sub_df["relative_score_main"].mean(), color='black', linestyle='--',
                               linewidth=0.5, label='Full Model', zorder=0)

                axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
                axs[i].set_xlabel("")
                axs[i].set_ylabel("")
                handles, labels = axs[i].get_legend_handles_labels()

            if model == "tabicl":
                add_tabicl_spans(axs[i])

            if i == len(model_configs) - 1:
                axs[i].set_ylim(0.2, 1.1)
                axs[i].get_legend().remove()
            else:
                axs[i].get_legend().remove()

            skip_xtick_labels(axs[i], model)

        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Normalized performance (ROC-AUC)")

        directory = f"./results/paper/" + ("" if benchmark_name == "all" else "app/")
        os.makedirs(directory, exist_ok=True)
        plt.savefig(f"{directory}/{config}_early_exit_{benchmark_name}.pdf", bbox_inches='tight')
        plt.close()
        save_legend(handles, labels, f"{directory}/{config}_early_exit_{benchmark_name}_legend.pdf")


# ── Plot 2: Prediction entropy ────────────────────────────────────────────────
def plot_early_exit_entropy():
    plt.rcParams.update(RCPARAMS)
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)
    metric = "prediction_entropy"

    for benchmark_name in benchmarks:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True, sharey=True, figsize=size)
        axs = axs.flatten()
        handles, labels = [], []

        for i, model in enumerate(model_configs.keys()):
            for m, probing in enumerate(probings):
                display_name = "Original decoder" if probing == "decoder" else "Individual decoder"
                if benchmark_name == "all":
                    sub_df = df[(df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()
                else:
                    sub_df = df[(df['benchmark'] == benchmark_name) & (df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()

                sub_df = sub_df.groupby(["dataset", "probing", "layer"], as_index=False).agg(relative_score=(metric, "mean"))
                sub_df = sub_df[sub_df["probing"] == probing]
                sub_df = sub_df[sub_df['layer'] != "main"].copy()
                sub_df['Layers'] = sub_df['layer'].map(order)
                sub_df['Type'] = sub_df['layer'].map(layer_type)
                sub_df = sub_df.set_index('Layers').loc[[order[c] for c in order.keys() if c in sub_df['layer'].unique()]].reset_index()
                line_sorted = sorted([int(x) for x in sub_df['dataset'].unique()], key=lambda x: all_tasks[x]['samples'], reverse=True)

                sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", color=colors[m],
                             style="dataset", style_order=line_sorted, markers=True, dashes=False,
                             linewidth=0.25, markersize=2, alpha=0.1, legend='')
                sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", markers=True,
                             dashes=False, markersize=4, linewidth=1.5, legend=True, estimator="mean",
                             errorbar=None, color=colors[m], label=display_name)

                axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
                axs[i].set_xlabel("")
                axs[i].set_ylabel("")
                handles, labels = axs[i].get_legend_handles_labels()

            if model == "tabicl":
                add_tabicl_spans(axs[i])

            if i == len(model_configs) - 1:
                axs[i].set_ylim(0.0, 0.8)
                axs[i].get_legend().remove()
            else:
                axs[i].get_legend().remove()

            skip_xtick_labels(axs[i], model)

        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Prediction entropy")

        directory = f"./results/paper/" + ("" if benchmark_name == "all" else "app/")
        os.makedirs(directory, exist_ok=True)
        plt.savefig(f"{directory}/{config}_early_exit_{benchmark_name}_{metric}.pdf", bbox_inches='tight')
        plt.close()
        save_legend(handles, labels, f"{directory}/{config}_early_exit_{benchmark_name}_{metric}_legend.pdf")


# ── Plot 3: ROC-AUC + Balanced accuracy (all models) ─────────────────────────
def plot_early_exit_auc_acc():
    rcparams_small = {**RCPARAMS, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8}
    plt.rcParams.update(rcparams_small)
    metrics = ["balanced_accuracy", "roc_auc"]
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    for benchmark_name in ["all"] + benchmarks:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True, sharey=True, figsize=size)
        axs = axs.flatten()
        handles, labels = [], []

        for i, model in enumerate(model_configs.keys()):
            for metric in metrics:
                for m, probing in enumerate(probings):
                    if benchmark_name == "all":
                        sub_df = df[(df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()
                    else:
                        sub_df = df[(df['benchmark'] == benchmark_name) & (df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()

                    sub_df = sub_df.groupby(["dataset", "probing", "layer"], as_index=False).agg(relative_score=(metric, "mean"))
                    sub_df_main = sub_df[(sub_df['layer'] == "main") & (sub_df["probing"] == "decoder")].copy()
                    sub_df = sub_df[sub_df["probing"] == probing]
                    sub_df = sub_df[sub_df['layer'] != "main"].copy()
                    sub_df['Layers'] = sub_df['layer'].map(order)
                    sub_df['Type'] = sub_df['layer'].map(layer_type)

                    sub_df_main["relative_score_clip"] = sub_df_main["relative_score"].clip(lower=0.5)
                    merged = sub_df.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
                    merged['relative_score'] = merged['relative_score'] / merged['relative_score_clip']
                    merged['relative_score_main'] = merged['relative_score_main'] / merged['relative_score_clip']
                    sub_df = merged

                    sub_df = sub_df.set_index('Layers').loc[[order[c] for c in order.keys() if c in sub_df['layer'].unique()]].reset_index()
                    line_sorted = sorted([int(x) for x in sub_df['dataset'].unique()], key=lambda x: all_tasks[x]['samples'], reverse=True)

                    if metric == "roc_auc":
                        linestyle = "-"
                        display_name = "Original decoder (ROC-AUC)" if probing == "decoder" else "Individual decoder (ROC-AUC)"
                        full_model_display_name = 'Full model (ROC-AUC)'
                    else:
                        linestyle = "--"
                        display_name = "Original decoder (balanced accuracy)" if probing == "decoder" else "Individual decoder (balanced accuracy)"
                        full_model_display_name = 'Full model (balanced accuracy)'

                    sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", linestyle=linestyle,
                                 color=colors[m], style="dataset", style_order=line_sorted, markers=True,
                                 dashes=False, linewidth=0.25, markersize=2, alpha=0.1, legend='')
                    sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", linestyle=linestyle,
                                 markers=True, dashes=False, markersize=4, linewidth=1.5, legend=True,
                                 estimator="mean", errorbar=None, color=colors[m], label=display_name)
                    axs[i].axhline(y=sub_df["relative_score_main"].mean(), color='black', linestyle=linestyle,
                                   linewidth=0.5, label=full_model_display_name, zorder=0)

                    axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
                    axs[i].set_xlabel("")
                    axs[i].set_ylabel("")
                    handles, labels = axs[i].get_legend_handles_labels()

                if i == len(model_configs) - 1:
                    axs[i].set_ylim(0.4, 1.2)
                    axs[i].get_legend().remove()
                else:
                    axs[i].get_legend().remove()

                skip_xtick_labels(axs[i], model)

        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Normalized performance")

        directory = f"./results/paper/" + ("" if benchmark_name == "all" else "app/")
        os.makedirs(directory, exist_ok=True)
        plt.savefig(f"{directory}/{config}_early_exit_{benchmark_name}_auc_acc.pdf", bbox_inches='tight')
        plt.close()
        save_legend(handles, labels, f"{directory}/{config}_early_exit_{benchmark_name}_auc_acc_legend.pdf")


# ── Plot 4: ROC-AUC + Balanced accuracy (tabpfn_v2_5 + limix_16m, paper) ─────
def plot_early_exit_auc_acc_paper():
    rcparams_small = {**RCPARAMS, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8}
    plt.rcParams.update(rcparams_small)
    metrics = ["balanced_accuracy", "roc_auc"]
    models = ["tabpfn_v2_5", "limix_16m"]
    cols2 = 2
    n_cols = min(cols2, len(models))
    n_rows = int(np.ceil(len(models) / n_cols))
    size = (1.5 * cols2 * n_cols + 1, 1.25 * cols2 * n_rows)

    for benchmark_name in ["all"]:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True, sharey=True, figsize=size)
        axs = axs.flatten() if n_cols > 1 else [axs]
        handles, labels = [], []

        for i, model in enumerate(models):
            for metric in metrics:
                for m, probing in enumerate(probings):
                    if benchmark_name == "all":
                        sub_df = df[(df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()
                    else:
                        sub_df = df[(df['benchmark'] == benchmark_name) & (df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()

                    sub_df = sub_df.groupby(["dataset", "probing", "layer"], as_index=False).agg(relative_score=(metric, "mean"))
                    sub_df_main = sub_df[(sub_df['layer'] == "main") & (sub_df["probing"] == "decoder")].copy()
                    sub_df = sub_df[sub_df["probing"] == probing]
                    sub_df = sub_df[sub_df['layer'] != "main"].copy()
                    sub_df['Layers'] = sub_df['layer'].map(order)
                    sub_df['Type'] = sub_df['layer'].map(layer_type)

                    sub_df_main["relative_score_clip"] = sub_df_main["relative_score"].clip(lower=0.5)
                    merged = sub_df.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
                    merged['relative_score'] = merged['relative_score'] / merged['relative_score_clip']
                    merged['relative_score_main'] = merged['relative_score_main'] / merged['relative_score_clip']
                    sub_df = merged

                    sub_df = sub_df.set_index('Layers').loc[[order[c] for c in order.keys() if c in sub_df['layer'].unique()]].reset_index()

                    if metric == "roc_auc":
                        linestyle = "-"
                        display_name = "Original decoder (ROC-AUC)" if probing == "decoder" else "Individual decoder (ROC-AUC)"
                        full_model_display_name = 'Full model (ROC-AUC)'
                    else:
                        linestyle = "--"
                        display_name = "Original decoder (balanced accuracy)" if probing == "decoder" else "Individual decoder (balanced accuracy)"
                        full_model_display_name = 'Full model (balanced accuracy)'

                    sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", linestyle=linestyle,
                                 markers=True, dashes=False, markersize=4, linewidth=1.5, legend=True,
                                 estimator="mean", color=colors[m], label=display_name)

                    axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
                    axs[i].set_xlabel("")
                    axs[i].set_ylabel("")
                    handles, labels = axs[i].get_legend_handles_labels()

                if i == len(models) - 1:
                    axs[i].set_ylim(0.5, 1.05)
                    axs[i].get_legend().remove()
                else:
                    axs[i].get_legend().remove()

                skip_xtick_labels(axs[i], model)

        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Performance")

        directory = "./results/paper/"
        os.makedirs(directory, exist_ok=True)
        plt.savefig(f"{directory}/{config}_early_exit_{benchmark_name}_auc_acc.pdf", bbox_inches='tight')
        plt.close()
        save_legend(handles, labels, f"{directory}/{config}_early_exit_{benchmark_name}_auc_acc_legend.pdf")

if __name__ == "__main__":
    plot_early_exit_roc_auc()
    plot_early_exit_entropy()
    plot_early_exit_auc_acc()
    plot_early_exit_auc_acc_paper()
    print("Done.")
