import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

mpl.rcParams['text.usetex'] = True

# ── Configuration ────────────────────────────────────────────────────────────
c_type = "c0"
config = c_type

nano_model_configs = {}
nano_model_configs["nanotabpfn_retrained"] = ["c0"]
nano_model_configs["looped_nanotabpfn"] = ["c0"]
nano_model_configs["onelayer_nanotabpfn"] = ["c0"]

baseline = {"tabpfn_v2_5": ["c0"], "tabpfn_v1": ["c0"]}

display_model_names = get_display_model_names()
benchmarks = ["PMLBmini", "TabArena"]
benchmark_name = "both" if len(benchmarks) == 2 else benchmarks[0]

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark)
    df_nano, task_id_with_errors = load_results(tasks, nano_model_configs, results_dir=f'../results/nanotabpfn/{benchmark}/')
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df_nano = df_nano[~df_nano['dataset'].isin(task_id_with_errors)]
    df_nano['benchmark'] = benchmark
    dfs.append(df_nano)
    all_tasks.update(tasks)

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark)
    df_base, task_id_with_errors = load_results(tasks, baseline, results_dir=f'../results/{benchmark}/')
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df_base = df_base[~df_base['dataset'].isin(task_id_with_errors)]
    df_base['benchmark'] = benchmark
    dfs.append(df_base)
    all_tasks.update(tasks)

df = pd.concat(dfs, ignore_index=True)

# ── Layer ordering ────────────────────────────────────────────────────────────
order = {}
layer_type = {}
for i in range(3):
    order[f"layer_{i}_col"] = f"Col ({i+1})"
    layer_type[f"layer_{i}_col"] = "Column embedder"
for i in range(3):
    order[f"layer_{i}_row"] = f"Row ({i+1})"
    layer_type[f"layer_{i}_row"] = "Row interactor"
for i in range(24):
    order[f"layer_{i}"] = f"{i+1}"
    layer_type[f"layer_{i}"] = "ICL predictor"
for i in range(12):
    order[f"layer_{i}_predictor"] = f"{i+1}"
    layer_type[f"layer_{i}_predictor"] = "ICL predictor"
layer_type["layer_0_encoder"] = "Input encoder"

# ── Shared settings ───────────────────────────────────────────────────────────
RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 12,
    "font.size": 10,
    "legend.fontsize": 10,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.titlesize": 10,
    "figure.labelsize": 12,
    "figure.dpi": 600,
}

task_types = "binary"
metric = "roc_auc"
colors = ["#0072B2", "#D55E00", "#009E73", "#000073", "#0FFF73"]
probings = ['decoder', "finetuned_decoder"]


# ── Plot 1: Looped nanoTabPFN early exit ─────────────────────────────────────
def plot_nanotabpfn_early_exit():
    plt.rcParams.update(RCPARAMS)
    figsize = (4, 3)
    f, ax = plt.subplots(figsize=figsize)

    models = ["looped_nanotabpfn", "nanotabpfn_retrained", "onelayer_nanotabpfn"]
    sub_df_baseline = None
    sub_df_main_ref = None
    handles_all, labels_all = [], []

    for v, model in enumerate(models):
        for m, probing in enumerate(probings):
            if model in ["looped_nanotabpfn", "onelayer_nanotabpfn"] and probing == "finetuned_decoder":
                continue
            if model == "nanotabpfn_retrained" and probing == "decoder":
                continue

            display_name = "Final Decoder" if probing == "decoder" else "Individual Decoder"

            sub_df = df[(df['base_config'] == config) & (df["task_type"] == task_types)].copy()
            sub_df = sub_df.groupby(["dataset", "model", "probing", "layer"], as_index=False).agg(relative_score=(metric, "mean"))

            sub_df_main = sub_df[(sub_df['layer'] == "main") & (sub_df["probing"] == "decoder") & (sub_df["model"] == list(baseline.keys())[0])].copy()
            sub_df_bl = sub_df[(sub_df['layer'] == "main") & (sub_df["probing"] == "decoder") & (sub_df["model"] == list(baseline.keys())[1])].copy()
            sub_df_model = sub_df[(sub_df["model"] == model) & (sub_df["probing"] == probing)]
            sub_df_model = sub_df_model[sub_df_model['layer'] != "main"].copy()
            sub_df_model['Layers'] = sub_df_model['layer'].map(order)
            sub_df_model['Type'] = sub_df_model['layer'].map(layer_type)

            sub_df_main["relative_score_clip"] = sub_df_main["relative_score"].clip(lower=0.5)

            sub_df_bl = sub_df_bl.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
            sub_df_bl['relative_score'] = sub_df_bl['relative_score'] / sub_df_bl['relative_score_clip']
            sub_df_bl['relative_score_main'] = sub_df_bl['relative_score_main'] / sub_df_bl['relative_score_clip']

            merged = sub_df_model.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
            merged['relative_score'] = merged['relative_score'] / merged['relative_score_clip']
            merged['relative_score_main'] = merged['relative_score_main'] / merged['relative_score_clip']
            sub_df_model = merged

            sub_df_model = sub_df_model.set_index('Layers').loc[[order[c] for c in order.keys() if c in sub_df_model['layer'].unique()]].reset_index()
            line_sorted = sorted([int(x) for x in sub_df_model['dataset'].unique()], key=lambda x: all_tasks[x]['samples'], reverse=True)

            sub_df_main_ref = sub_df_model
            sub_df_baseline = sub_df_bl

            if model == "onelayer_nanotabpfn":
                res = sub_df_model[sub_df_model["layer"] == "layer_0"]["relative_score"]
                avg = res.mean()
                ax.plot(0, avg, 'o', color='red', markersize=4, label='nanoTabPFN$_{1l}$', alpha=0.9)
                sns.scatterplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", s=2, alpha=0.1, color='red', label='')
                ax.axhline(y=avg, color='red', linestyle='--', linewidth=1.0, zorder=0)

            elif model == "looped_nanotabpfn":
                disp = 'nanoTabPFN$_{looped}$'
                sns.lineplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", markers=True, dashes=False,
                             markersize=4, linewidth=1.5, legend=True, estimator="mean", errorbar=None,
                             color=colors[v], label=disp, zorder=99)
                sns.lineplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", color=colors[v],
                             style="dataset", style_order=line_sorted, markers=True, dashes=False,
                             linewidth=0.25, markersize=2, alpha=0.1, legend='')

            elif model == "nanotabpfn_retrained":
                line_style = "--" if probing == "decoder" else "-"
                disp = 'nanoTabPFN$_{6l}$' + f'\n({display_name})'
                sns.lineplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", markers=True, dashes=False,
                             markersize=4, linestyle=line_style, linewidth=1.5, legend=True, estimator="mean",
                             errorbar=None, color=colors[v], label=disp)
                sns.lineplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", color=colors[v],
                             linestyle=line_style, style="dataset", style_order=line_sorted, markers=True,
                             dashes=False, linewidth=0.25, markersize=2, alpha=0.1, legend='')

    if sub_df_main_ref is not None:
        ax.axhline(y=sub_df_main_ref["relative_score_main"].mean(), color='black', linestyle='--', linewidth=1.0, label='TabPFN(2.5)', zorder=0)
    if sub_df_baseline is not None:
        ax.axhline(y=sub_df_baseline["relative_score"].mean(), color='grey', linestyle='--', linewidth=1.0, label='TabPFN(v1)', zorder=0)

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_ylim(0.45, 1.05)

    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()

    unique = {}
    for handle, label in zip(handles, labels):
        if label not in unique:
            unique[label] = handle
    ax.legend(handles=list(unique.values()), labels=list(unique.keys()), loc="lower right", frameon=True, ncol=1)

    f.supxlabel("Layers (in forward-pass order)", y=-0.03)
    f.supylabel("Normalized performance", x=-0.04)

    directory = "./results/paper/"
    os.makedirs(directory, exist_ok=True)
    plt.savefig(f"{directory}/looped_transformer_early_exit_{benchmark_name}_{config}.pdf", bbox_inches='tight')
    plt.close()


# ── Plot 2: Per-dataset scatter (looped vs retrained) ────────────────────────
def plot_nanotabpfn_per_dataset():
    plt.rcParams.update(RCPARAMS)

    sub_df = df[(df['layer'] == "main") & (df["probing"] == "decoder")].copy()
    sub_df = sub_df.groupby(["benchmark", "dataset", "model"], as_index=False).agg(relative_score=(metric, "mean"))

    pivot = (
        sub_df
        .pivot(index="dataset", columns="model", values="relative_score")
        .join(sub_df[["dataset", "benchmark"]].drop_duplicates().set_index("dataset"))
    )

    benchmarks_uniq = pivot["benchmark"].unique()
    bench_colors = ["#0072B2", "#D55E00", "#009E73"]
    benchmark_to_color = dict(zip(benchmarks_uniq, bench_colors))

    figsize = (3, 3)
    plt.figure(figsize=figsize)

    for benchmark, group in pivot.groupby("benchmark"):
        plt.scatter(
            group["tabpfn_v2_5"],
            group["looped_nanotabpfn"],
            color=benchmark_to_color[benchmark],
            label=benchmark,
            alpha=0.8,
        )

    lims = [pivot[["tabpfn_v2_5", "looped_nanotabpfn"]].min().min(),
            pivot[["tabpfn_v2_5", "looped_nanotabpfn"]].max().max()]
    plt.plot(lims, lims, color="black", linewidth=1)

    plt.xlabel('nanoTabPFN$_{6l}$')
    plt.ylabel('nanoTabPFN$_{looped}$')
    plt.legend(title="Benchmark", loc="upper left")

    directory = "./results/paper/"
    os.makedirs(directory, exist_ok=True)
    plt.savefig(f"{directory}/looped_transformer_per_dataset_{config}.pdf", bbox_inches='tight')
    plt.close()


# ── Plot 3: Appendix - looped_onelayer_nanotabpfn variants ───────────────────
def plot_nanotabpfn_appendix():
    plt.rcParams.update(RCPARAMS)
    figsize = (5, 3)
    f, ax = plt.subplots(figsize=figsize)

    models = ["looped_onelayer_nanotabpfn", "nanotabpfn_retrained", "onelayer_nanotabpfn"]
    sub_df_baseline = None
    sub_df_main_ref = None

    for v, model in enumerate(models):
        for m, probing in enumerate(probings):
            if model in ["looped_nanotabpfn", "onelayer_nanotabpfn"] and probing == "finetuned_decoder":
                continue
            if model in ["nanotabpfn_retrained"] and probing == "decoder":
                continue

            display_name = "Final Decoder" if probing == "decoder" else "Individual Decoder"

            sub_df = df[(df['base_config'] == config) & (df["task_type"] == task_types)].copy()
            sub_df = sub_df.groupby(["dataset", "model", "probing", "layer"], as_index=False).agg(relative_score=(metric, "mean"))

            sub_df_main = sub_df[(sub_df['layer'] == "main") & (sub_df["probing"] == "decoder") & (sub_df["model"] == list(baseline.keys())[0])].copy()
            sub_df_bl = sub_df[(sub_df['layer'] == "main") & (sub_df["probing"] == "decoder") & (sub_df["model"] == list(baseline.keys())[1])].copy()
            sub_df_model = sub_df[(sub_df["model"] == model) & (sub_df["probing"] == probing)]
            sub_df_model = sub_df_model[sub_df_model['layer'] != "main"].copy()
            sub_df_model['Layers'] = sub_df_model['layer'].map(order)
            sub_df_model['Type'] = sub_df_model['layer'].map(layer_type)

            sub_df_main["relative_score_clip"] = sub_df_main["relative_score"].clip(lower=0.5)

            sub_df_bl = sub_df_bl.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
            sub_df_bl['relative_score'] = sub_df_bl['relative_score'] / sub_df_bl['relative_score_clip']
            sub_df_bl['relative_score_main'] = sub_df_bl['relative_score_main'] / sub_df_bl['relative_score_clip']

            merged = sub_df_model.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
            merged['relative_score'] = merged['relative_score'] / merged['relative_score_clip']
            merged['relative_score_main'] = merged['relative_score_main'] / merged['relative_score_clip']
            sub_df_model = merged

            sub_df_model = sub_df_model.set_index('Layers').loc[[order[c] for c in order.keys() if c in sub_df_model['layer'].unique()]].reset_index()
            line_sorted = sorted([int(x) for x in sub_df_model['dataset'].unique()], key=lambda x: all_tasks[x]['samples'], reverse=True)

            sub_df_main_ref = sub_df_model
            sub_df_baseline = sub_df_bl

            if model == "onelayer_nanotabpfn":
                res = sub_df_model[sub_df_model["layer"] == "layer_0"]["relative_score"]
                avg = res.mean()
                ax.plot(0, avg, 'o', color='red', markersize=4, label='nanoTabPFN$_{1l}$', alpha=0.9)
                sns.scatterplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", s=2, alpha=0.1, color='red', label='')
                ax.axhline(y=avg, color='red', linestyle='--', linewidth=1.0, zorder=0)

            elif model == "nanotabpfn_retrained":
                line_style = "-." if probing == "decoder" else "-"
                disp = 'nanoTabPFN$_{6l}$'
                sns.lineplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", markers=True, dashes=False,
                             markersize=4, linestyle=line_style, linewidth=1.5, legend=True, estimator="mean",
                             errorbar=None, color=colors[v], label=disp)
                sns.lineplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", color=colors[v],
                             linestyle=line_style, style="dataset", style_order=line_sorted, markers=True,
                             dashes=False, linewidth=0.25, markersize=2, alpha=0.1, legend='')
            else:
                line_style = "-." if probing == "decoder" else "-"
                disp = model
                sns.lineplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", markers=True, dashes=False,
                             markersize=4, linestyle=line_style, linewidth=1.5, legend=True, estimator="mean",
                             errorbar=None, color=colors[v], label=disp)
                sns.lineplot(ax=ax, data=sub_df_model, x="Layers", y="relative_score", color=colors[v],
                             linestyle=line_style, style="dataset", style_order=line_sorted, markers=True,
                             dashes=False, linewidth=0.25, markersize=2, alpha=0.1, legend='')

    if sub_df_main_ref is not None:
        ax.axhline(y=sub_df_main_ref["relative_score_main"].mean(), color='black', linestyle='--', linewidth=1.0, label='TabPFN(v2.5)', zorder=0)
    if sub_df_baseline is not None:
        ax.axhline(y=sub_df_baseline["relative_score"].mean(), color='grey', linestyle='--', linewidth=1.0, label='TabPFN(v1)', zorder=0)

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_ylim(0.55, 1.05)

    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()

    unique = {}
    for handle, label in zip(handles, labels):
        if label not in unique:
            unique[label] = handle
    ax.legend(handles=list(unique.values()), labels=list(unique.keys()), loc="lower right", frameon=True, ncol=1)

    f.supxlabel("Layers (in forward-pass order)", y=-0.03)
    f.supylabel("Normalized performance", x=-0.04)

    directory = "./results/paper/app/nanotabpfn/"
    os.makedirs(directory, exist_ok=True)
    plt.savefig(f"{directory}/nanotabpfn_early_exit_{benchmark_name}_{config}.pdf", bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    plot_nanotabpfn_early_exit()
    plot_nanotabpfn_per_dataset()
    plot_nanotabpfn_appendix()
    print("Done.")
