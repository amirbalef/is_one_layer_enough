import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

mpl.rcParams['text.usetex'] = True

# ── Configuration ─────────────────────────────────────────────────────────────
c_type = "c0"
config = c_type

model_configs = {}
model_configs["nanotabpfn_retrained"] = ["c0"]
model_configs["looped_nanotabpfn"] = ["c0"]
model_configs["onelayer_nanotabpfn"] = ["c0"]

baseline = {"tabpfn_v2_5": ["c0"], "tabpfn_v1": ["c0"]}

display_model_names = get_display_model_names()
display_model_names["nanotabpfn_retrained"] = r'nanoTabPFN$_{6l}$'
display_model_names["onelayer_nanotabpfn"] = r'nanoTabPFN$_{1l}$'
display_model_names["looped_nanotabpfn"] = r'nanoTabPFN$_{looped}$'

benchmarks = ["TabArena", "OpenMLCC18"]
benchmark_name = "both" if len(benchmarks) == 2 else benchmarks[0]

# ── Layer ordering ─────────────────────────────────────────────────────────────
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

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark, task_type="multiclass")
    df_nano, task_id_with_errors = load_results(
        tasks, model_configs,
        results_dir=f'../../results/multiclass_nano/{benchmark}/',
        raw_predictions=True,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df_nano = df_nano[~df_nano['dataset'].isin(task_id_with_errors)]
    df_nano['benchmark'] = benchmark
    dfs.append(df_nano)
    all_tasks.update(tasks)

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark, task_type="multiclass")
    df_bl, task_id_with_errors = load_results(
        tasks, baseline,
        results_dir=f'../../results/multiclass_nano/{benchmark}/',
        raw_predictions=True,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df_bl = df_bl[~df_bl['dataset'].isin(task_id_with_errors)]
    df_bl['benchmark'] = benchmark
    dfs.append(df_bl)
    all_tasks.update(tasks)

df = pd.concat(dfs, ignore_index=True)

# ── Compute metrics ───────────────────────────────────────────────────────────
le = LabelEncoder()


def encode_row(row):
    return le.fit_transform(row["y_test"])


df["y_test_encoded"] = df.apply(encode_row, axis=1)


def compute_auc(y_true, y_proba):
    try:
        return roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
    except ValueError:
        return np.nan


df["roc_auc"] = Parallel(n_jobs=-1)(
    delayed(compute_auc)(np.array(t), np.array(p))
    for t, p in zip(df["y_test_encoded"], df["y_pred_proba"])
)


# ── Plot: early exit (looped + nanoTabPFN comparison) ─────────────────────────
def plot_nanotabpfn_early_exit():
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    metric = "roc_auc"
    colors = ["#0072B2", "#D55E00", "#009E73", "#000073", "#0FFF73"]
    probings = ['decoder', "finetuned_decoder"]
    models = ["looped_nanotabpfn", "nanotabpfn_retrained", "onelayer_nanotabpfn"]

    figsize = (4, 3)
    f, ax = plt.subplots(figsize=figsize)

    sub_df_baseline = None
    sub_df_main_ref = None

    for v, model in enumerate(models):
        for m, probing in enumerate(probings):
            if model in ["looped_nanotabpfn", "onelayer_nanotabpfn"] and probing == "finetuned_decoder":
                continue
            if model == "nanotabpfn_retrained" and probing == "decoder":
                continue

            display_name = "Final Decoder" if probing == "decoder" else "Individual Decoder"

            sub_df = df[
                (df['base_config'] == config) & (df["task_type"] == task_types)
            ].copy()
            sub_df = sub_df.groupby(
                ["dataset", "model", "probing", "layer"], as_index=False
            ).agg(relative_score=(metric, "mean"))

            sub_df_main = sub_df[
                (sub_df['layer'] == "main") &
                (sub_df["probing"] == "decoder") &
                (sub_df["model"] == list(baseline.keys())[0])
            ].copy()
            sub_df_bl = sub_df[
                (sub_df['layer'] == "main") &
                (sub_df["probing"] == "decoder") &
                (sub_df["model"] == list(baseline.keys())[1])
            ].copy()
            sub_df_m = sub_df[
                (sub_df["model"] == model) & (sub_df["probing"] == probing)
            ]
            sub_df_m = sub_df_m[sub_df_m['layer'] != "main"].copy()
            sub_df_m['Layers'] = sub_df_m['layer'].map(order)

            sub_df_main["relative_score_clip"] = sub_df_main["relative_score"].clip(lower=0.5)

            sub_df_bl = sub_df_bl.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
            sub_df_bl['relative_score'] = sub_df_bl['relative_score'] / sub_df_bl['relative_score_clip']
            sub_df_bl['relative_score_main'] = sub_df_bl['relative_score_main'] / sub_df_bl['relative_score_clip']

            merged = sub_df_m.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
            merged['relative_score'] = merged['relative_score'] / merged['relative_score_clip']
            merged['relative_score_main'] = merged['relative_score_main'] / merged['relative_score_clip']
            sub_df_m = merged

            if len(sub_df_m) == 0:
                continue

            sub_df_m = sub_df_m.set_index('Layers').loc[
                [order[c] for c in order.keys() if c in sub_df_m['layer'].unique()]
            ].reset_index()
            line_sorted = sorted(
                [int(x) for x in sub_df_m['dataset'].unique()],
                key=lambda x: all_tasks[x]['samples'], reverse=True
            )

            sub_df_main_ref = sub_df_m
            sub_df_baseline = sub_df_bl

            if model == "onelayer_nanotabpfn":
                res = sub_df_m[sub_df_m["layer"] == "layer_0"]["relative_score"]
                avg = res.mean()
                ax.plot(0, avg, 'o', color='red', markersize=4,
                        label=r'nanoTabPFN$_{1l}$', alpha=0.9)
                sns.scatterplot(ax=ax, data=sub_df_m, x="Layers", y="relative_score",
                                s=2, alpha=0.1, color='red', label='')
                ax.axhline(y=avg, color='red', linestyle='--', linewidth=1.0, zorder=0)

            elif model == "looped_nanotabpfn":
                disp = r'nanoTabPFN$_{looped}$'
                sns.lineplot(ax=ax, data=sub_df_m, x="Layers", y="relative_score",
                             markers=True, dashes=False, markersize=4, linewidth=1.5,
                             legend=True, estimator="mean", errorbar=None,
                             color=colors[v], label=disp, zorder=99)
                sns.lineplot(ax=ax, data=sub_df_m, x="Layers", y="relative_score",
                             color=colors[v], style="dataset", style_order=line_sorted,
                             markers=True, dashes=False, linewidth=0.25, markersize=2,
                             alpha=0.1, legend='')

            else:
                line_style = "--" if probing == "decoder" else "-"
                disp = r'nanoTabPFN$_{6l}$' + f'\n({display_name})'
                sns.lineplot(ax=ax, data=sub_df_m, x="Layers", y="relative_score",
                             markers=True, dashes=False, markersize=4, linestyle=line_style,
                             linewidth=1.5, legend=True, estimator="mean", errorbar=None,
                             color=colors[v], label=disp)
                sns.lineplot(ax=ax, data=sub_df_m, x="Layers", y="relative_score",
                             color=colors[v], linestyle=line_style, style="dataset",
                             style_order=line_sorted, markers=True, dashes=False,
                             linewidth=0.25, markersize=2, alpha=0.1, legend='')

    if sub_df_main_ref is not None:
        ax.axhline(y=sub_df_main_ref["relative_score_main"].mean(), color='black',
                   linestyle='--', linewidth=1.0, label='TabPFN(2.5)', zorder=0)
    if sub_df_baseline is not None:
        ax.axhline(y=sub_df_baseline["relative_score"].mean(), color='grey',
                   linestyle='--', linewidth=1.0, label='TabPFN(v1)', zorder=0)

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_ylim(0.45, 1.05)

    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()

    unique = {}
    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h
    ax.legend(handles=list(unique.values()), labels=list(unique.keys()),
              loc="lower right", frameon=True, ncol=1)

    f.supxlabel("Layers (in forward-pass order)", y=-0.03)
    f.supylabel("Normalized performance", x=-0.04)

    directory = "../results/paper/multiclass/"
    os.makedirs(directory, exist_ok=True)
    plt.savefig(f"{directory}/looped_transformer_early_exit_{benchmark_name}_{config}.pdf",
                bbox_inches='tight')
    plt.close()


# ── Plot: per-dataset scatter ─────────────────────────────────────────────────
def plot_nanotabpfn_per_dataset():
    plt.rcParams.update(RCPARAMS)

    for metric in ["balanced_accuracy", "roc_auc"]:
        sub_df = df[(df['layer'] == "main") & (df["probing"] == "decoder")].copy()
        sub_df = sub_df.groupby(
            ["benchmark", "dataset", "model"], as_index=False
        ).agg(relative_score=(metric, "mean"))

        pivot = (
            sub_df.pivot(index="dataset", columns="model", values="relative_score")
            .join(sub_df[["dataset", "benchmark"]].drop_duplicates().set_index("dataset"))
        )

        benchmarks_uniq = pivot["benchmark"].unique()
        bench_colors = ["#0072B2", "#D55E00", "#009E73"]
        benchmark_to_color = dict(zip(benchmarks_uniq, bench_colors))

        figsize = (3, 3)
        plt.figure(figsize=figsize)

        for benchmark, group in pivot.groupby("benchmark"):
            plt.scatter(
                group["nanotabpfn_retrained"],
                group["looped_nanotabpfn"],
                color=benchmark_to_color[benchmark],
                label=benchmark,
                alpha=0.8,
            )

        lims = [pivot[["nanotabpfn_retrained", "looped_nanotabpfn"]].min().min(),
                pivot[["nanotabpfn_retrained", "looped_nanotabpfn"]].max().max()]
        plt.plot(lims, lims, color="black", linewidth=1)

        plt.xlabel(r'nanoTabPFN$_{6l}$')
        plt.ylabel(r'nanoTabPFN$_{looped}$')
        plt.legend(title="Benchmark", loc="upper left")

        directory = "../results/paper/multiclass/"
        os.makedirs(directory, exist_ok=True)
        suffix = f"_{metric}" if metric != "balanced_accuracy" else ""
        plt.savefig(f"{directory}/looped_transformer_per_dataset_{config}{suffix}.pdf",
                    bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    plot_nanotabpfn_early_exit()
    plot_nanotabpfn_per_dataset()
    print("Done.")
