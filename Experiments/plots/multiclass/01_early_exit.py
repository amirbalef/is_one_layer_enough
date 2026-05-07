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
model_configs["tabpfn_v1"] = [c_type]
model_configs["tabpfn_v2"] = [c_type]
model_configs["tabpfn_v2_5"] = [c_type]
model_configs["tabicl"] = [c_type]
model_configs["limix_2m"] = [c_type]
model_configs["limix_16m"] = [c_type]

display_model_names = get_display_model_names()
benchmarks = ["TabArena"]
benchmark_name = "both" if len(benchmarks) == 2 else benchmarks[0]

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
layer_type["layer_0_encoder"] = "Input encoder"

# ── Shared rcParams ────────────────────────────────────────────────────────────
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

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark, task_type="multiclass")
    df, task_id_with_errors = load_results(
        tasks, model_configs,
        results_dir=f'../../results/multiclass/{benchmark}/',
        raw_predictions=True,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df = df[~df['dataset'].isin(task_id_with_errors)]
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)

df = pd.concat(dfs, ignore_index=True)

# ── Compute metrics from raw predictions ──────────────────────────────────────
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


def compute_entropy(y_proba):
    y_proba = np.asarray(y_proba)
    eps = 1e-12
    y_proba = np.clip(y_proba, eps, 1.0)
    return -np.sum(y_proba * np.log(y_proba), axis=1).mean()


df["prediction_entropy"] = Parallel(n_jobs=-1)(
    delayed(compute_entropy)(p) for p in df["y_pred_proba"]
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def save_legend(handles, labels, path, ncol=8):
    unique = {}
    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h
    fig = plt.figure()
    fig.legend(handles=list(unique.values()), labels=list(unique.keys()),
               loc="center", frameon=False, ncol=ncol)
    fig.canvas.draw()
    fig.savefig(path, bbox_inches='tight')
    plt.close()


def add_tabicl_spans(ax):
    ax.axvspan(0, 2.49, color="yellow", alpha=0.1, zorder=-99)
    ax.text(x=(0 + 2.49) / 2, y=0.5, s="Column embedder",
            rotation=90, va="center", ha="right",
            transform=ax.get_xaxis_transform(), fontsize=8, alpha=1.0, color="orange")
    ax.axvspan(2.51, 5.5, color="orange", alpha=0.1, zorder=-99)
    ax.text(x=(2.51 + 5.5) / 2, y=0.5, s="Row-wise interaction",
            rotation=90, va="center", ha="right",
            transform=ax.get_xaxis_transform(), fontsize=8, alpha=0.7, color="red")


def skip_xtick_labels(ax, model):
    step = 3 if model == "tabpfn_v2_5" else 2
    for j, label in enumerate(ax.get_xticklabels()):
        if j % step != 0:
            label.set_visible(False)


# ── Plot: early exit ROC-AUC ──────────────────────────────────────────────────
def plot_early_exit_roc_auc():
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    metric = "roc_auc"
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9"]
    probings = ['decoder', "finetuned_decoder"]

    cols = 3
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    for benchmark_name in benchmarks:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True,
                              sharey=True, figsize=size)
        axs = axs.flatten()

        for i, model in enumerate(model_configs.keys()):
            sub_df = df[
                (df['benchmark'] == benchmark_name) &
                (df['base_config'] == config) &
                (df["task_type"] == task_types)
            ].copy()
            sub_df = sub_df.groupby(
                ["dataset", "model", "probing", "layer"], as_index=False
            ).agg(relative_score=(metric, "mean"))

            sub_df_main = sub_df[
                (sub_df['layer'] == "main") &
                (sub_df["probing"] == "decoder") &
                (sub_df["model"] == model)
            ].copy()
            sub_df_main["relative_score_clip"] = sub_df_main["relative_score"].clip(lower=0.1)

            for m, probing in enumerate(probings):
                sub_df_m = sub_df[
                    (sub_df["model"] == model) & (sub_df["probing"] == probing)
                ].copy()
                sub_df_m = sub_df_m[sub_df_m['layer'] != "main"]
                sub_df_m['Layers'] = sub_df_m['layer'].map(order)
                sub_df_m['Type'] = sub_df_m['layer'].map(layer_type)

                merged = sub_df_m.merge(sub_df_main[["dataset", "relative_score_clip"]],
                                        on='dataset')
                merged['relative_score'] = merged['relative_score'] / merged['relative_score_clip']

                if len(merged) == 0:
                    continue

                merged = merged.set_index('Layers').loc[
                    [order[c] for c in order.keys() if c in merged['layer'].unique()]
                ].reset_index()
                line_sorted = sorted(
                    [int(x) for x in merged['dataset'].unique()],
                    key=lambda x: all_tasks[x]['samples'], reverse=True
                )

                line_style = "--" if probing == "decoder" else "-"
                label = f"{display_model_names.get(model, model)} ({'Final' if probing == 'decoder' else 'Indiv.'})"
                sns.lineplot(ax=axs[i], data=merged, x="Layers", y="relative_score",
                             markers=True, dashes=False, markersize=4, linestyle=line_style,
                             linewidth=1.5, legend=True, estimator="mean", errorbar=None,
                             color=colors[m], label=label, zorder=99)
                sns.lineplot(ax=axs[i], data=merged, x="Layers", y="relative_score",
                             color=colors[m], linestyle=line_style, style="dataset",
                             style_order=line_sorted, markers=True, dashes=False,
                             linewidth=0.25, markersize=2, alpha=0.1, legend='')

            if model == "tabicl":
                add_tabicl_spans(axs[i])

            axs[i].axhline(y=1, color='grey', linestyle='--', linewidth=0.5,
                           label='Full model', zorder=0)
            axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
            axs[i].set_xlabel("")
            axs[i].set_ylabel("")
            skip_xtick_labels(axs[i], model)
            handles, labels = axs[i].get_legend_handles_labels()
            axs[i].get_legend().remove()

        axs[-1].set_ylim(0.25, 1.1)
        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Normalized performance (multiclass ROC-AUC)")

        directory = "../results/paper/multiclass/"
        os.makedirs(directory, exist_ok=True)
        plt.savefig(f"{directory}/early_exit_{benchmark_name}_{metric}.pdf", bbox_inches='tight')
        plt.close()
        save_legend(handles, labels,
                    f"{directory}/early_exit_{benchmark_name}_{metric}_legend.pdf")


# ── Plot: early exit prediction entropy ───────────────────────────────────────
def plot_early_exit_entropy():
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    metric = "prediction_entropy"
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9"]

    cols = 3
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    for benchmark_name in benchmarks:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True,
                              sharey=True, figsize=size)
        axs = axs.flatten()

        for i, model in enumerate(model_configs.keys()):
            sub_df = df[
                (df['benchmark'] == benchmark_name) &
                (df['base_config'] == config) &
                (df["task_type"] == task_types) &
                (df["model"] == model) &
                (df["probing"] == "decoder")
            ].copy()
            sub_df = sub_df.groupby(
                ["dataset", "base_config", "config"], as_index=False
            ).agg(relative_score=(metric, "mean"))
            sub_df = sub_df[sub_df['base_config'] == config]
            sub_df['Layers'] = sub_df['config'].map(order)
            sub_df = sub_df[sub_df['layer'] != "main"] if 'layer' in sub_df.columns else sub_df

            line_sorted = sorted(
                [int(x) for x in sub_df['dataset'].unique()],
                key=lambda x: all_tasks[x]['samples'], reverse=True
            )
            sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score",
                         color=colors[i], style="dataset", style_order=line_sorted,
                         markers=True, dashes=False, linewidth=0.25, markersize=2,
                         alpha=0.1, legend='')
            sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score",
                         markers=True, dashes=False, markersize=4, linewidth=1.5,
                         legend=True, estimator="mean", errorbar=None,
                         color=colors[i], label=benchmark_name)

            if model == "tabicl":
                add_tabicl_spans(axs[i])

            axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
            axs[i].set_xlabel("")
            axs[i].set_ylabel("")
            skip_xtick_labels(axs[i], model)
            handles, labels = axs[i].get_legend_handles_labels()
            axs[i].get_legend().remove()

        axs[-1].set_ylim(0.0, 1.3)
        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Prediction entropy")

        directory = "../results/paper/multiclass/"
        os.makedirs(directory, exist_ok=True)
        plt.savefig(f"{directory}/early_exit_{benchmark_name}_{metric}.pdf", bbox_inches='tight')
        plt.close()
        save_legend(handles, labels,
                    f"{directory}/early_exit_{benchmark_name}_{metric}_legend.pdf")


if __name__ == "__main__":
    plot_early_exit_roc_auc()
    plot_early_exit_entropy()
    print("Done.")
