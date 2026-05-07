import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

# ── Configuration ─────────────────────────────────────────────────────────────
c_desc = {
    "c2": " Skipping\n layer $m$",
    "c3": " Repeating\n layer $m$ ",
    "c4": " Swapping\n layers $m$ and $m + 1$",
}

model_configs = {}
model_configs["tabpfn_v1"] = ["c0"] + ["c4_p" + str(i) for i in range(11)]
model_configs["tabpfn_v2"] = ["c0"] + ["c4_p" + str(i) for i in range(11)]
model_configs["tabpfn_v2_5"] = ["c0"] + ["c4_p" + str(i) for i in range(23)]
model_configs["tabicl"] = (["c0"] + ["c4_p" + str(i) for i in range(11)] +
                            ["c4_r" + str(i) for i in range(2)] +
                            ["c4_c" + str(i) for i in range(2)])
model_configs["limix_2m"] = ["c0"] + ["c4_p" + str(i) for i in range(11)]
model_configs["limix_16m"] = ["c0"] + ["c4_p" + str(i) for i in range(11)]

for c_type in ["c2", "c3"]:
    model_configs["tabpfn_v1"] += [c_type + "_p" + str(i) for i in range(12)]
    model_configs["tabpfn_v2"] += [c_type + "_p" + str(i) for i in range(12)]
    model_configs["tabpfn_v2_5"] += [c_type + "_p" + str(i) for i in range(24)]
    model_configs["tabicl"] += ([c_type + "_p" + str(i) for i in range(12)] +
                                  [c_type + "_r" + str(i) for i in range(3)] +
                                  [c_type + "_c" + str(i) for i in range(3)])
    model_configs["limix_2m"] += [c_type + "_p" + str(i) for i in range(12)]
    model_configs["limix_16m"] += [c_type + "_p" + str(i) for i in range(12)]

display_model_names = get_display_model_names()
benchmarks = ["TabArena"]

# ── Layer ordering ─────────────────────────────────────────────────────────────
order = {"layer_0_encoder": "Input encoder"}
layer_type = {}

for c_type in ["c2", "c3"]:
    for i in range(3):
        order[f"{c_type}_c{i}"] = f"$C_{i+1}$"
        layer_type[f"{c_type}_c{i}"] = "Column embedder"
    for i in range(3):
        order[f"{c_type}_r{i}"] = f"$R_{i+1}$"
        layer_type[f"{c_type}_r{i}"] = "Row interactor"
    for i in range(24):
        order[f"{c_type}_p{i}"] = f"${i+1}$"
        layer_type[f"{c_type}_p{i}"] = "ICL predictor"

for i in range(2):
    order[f"c4_c{i}"] = f"$C_{i+1}$"
    layer_type[f"c4_c{i}"] = "Column embedder"
for i in range(2):
    order[f"c4_r{i}"] = f"$R_{i+1}$"
    layer_type[f"c4_r{i}"] = "Row interactor"
for i in range(24):
    order[f"c4_p{i}"] = f"${i+1}$"
    layer_type[f"c4_p{i}"] = "ICL predictor"

layer_type["layer_0_encoder"] = "Input encoder"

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
    "figure.labelsize": 12,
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
        layerwise_probing=False,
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
def add_tabicl_spans(ax):
    ax.axvspan(0, 2.49, color="yellow", alpha=0.1, zorder=-99)
    ax.text(x=(0 + 2.49) / 2, y=0.38, s="Column embedder",
            rotation=90, va="center", ha="right",
            transform=ax.get_xaxis_transform(), fontsize=8, alpha=1.0, color="orange")
    ax.axvspan(2.51, 5.5, color="orange", alpha=0.1, zorder=-99)
    ax.text(x=(2.51 + 5.5) / 2, y=0.4, s="Row-wise interaction",
            rotation=90, va="center", ha="right",
            transform=ax.get_xaxis_transform(), fontsize=8, alpha=0.7, color="red")


def skip_xtick_labels(ax, model):
    step = 3 if model == "tabpfn_v2_5" else 2
    for j, label in enumerate(ax.get_xticklabels()):
        if j % step != 0:
            label.set_visible(False)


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


def _plot_interventions(metric, ylabel, ylim, filename_suffix):
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    colors = ["#0072B2", "#D55E00", "#009E73"]

    cols = 3
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    directory = "../results/paper/multiclass/"
    os.makedirs(directory, exist_ok=True)

    for benchmark_name in benchmarks:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True,
                              sharey=True, figsize=size)
        axs = axs.flatten()

        handles, labels = [], []

        for i, model in enumerate(model_configs.keys()):
            layer_map = None
            for m, (base_config, config_desc) in enumerate(c_desc.items()):
                sub_df = df[
                    (df['benchmark'] == benchmark_name) &
                    (df["task_type"] == task_types) &
                    (df["model"] == model) &
                    (df["layer"] == "main") &
                    (df["probing"] == "decoder")
                ].copy()
                sub_df = sub_df.groupby(
                    ["dataset", "base_config", "config"], as_index=False
                ).agg(relative_score=(metric, "mean"))

                if metric != "prediction_entropy":
                    sub_df_main = sub_df[sub_df['base_config'] == "c0"].copy()
                    sub_df = sub_df[sub_df['base_config'] == base_config]
                    sub_df_main["relative_score"] = sub_df_main["relative_score"].clip(lower=0.5)
                    merged = sub_df.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
                    merged['relative_score'] = merged['relative_score'] / merged['relative_score_main']
                    sub_df = merged
                else:
                    sub_df = sub_df[sub_df['base_config'] == base_config]

                sub_df['Layers'] = sub_df['config'].map(order)
                sub_df = sub_df.set_index('Layers').loc[
                    [order[c] for c in order.keys() if c in sub_df['config'].unique()]
                ].reset_index()

                if layer_map is None:
                    layer_map = {v: i for i, v in enumerate(sub_df["Layers"].unique())}

                sub_df["Layers_num"] = sub_df["Layers"].map(layer_map)
                offset = 0.5 if base_config == "c4" else 0.0
                sub_df["Layers_shifted"] = sub_df["Layers_num"] + offset

                if m == 0:
                    n_layers = sub_df["Layers_num"].nunique()
                    axs[i].xaxis.set_major_locator(mticker.FixedLocator(np.arange(n_layers)))
                    axs[i].xaxis.set_major_formatter(mticker.FixedFormatter(np.arange(n_layers)))

                line_sorted = sorted(
                    [int(x) for x in sub_df['dataset'].unique()],
                    key=lambda x: all_tasks[x]['samples'], reverse=True
                )

                sns.lineplot(ax=axs[i], data=sub_df, x="Layers_shifted", y="relative_score",
                             color=colors[m], style="dataset", style_order=line_sorted,
                             markers=True, dashes=False, linewidth=0.5, markersize=2,
                             alpha=0.1, legend='')
                sns.lineplot(ax=axs[i], data=sub_df, x="Layers_shifted", y="relative_score",
                             markers=True, dashes=False, linewidth=1.5, legend=True,
                             estimator="mean", errorbar=None, alpha=0.9,
                             color=colors[m], label=config_desc, zorder=99)

                if m == 0:
                    axs[i].set_xticklabels(list(layer_map.keys()))
                    if model == "tabicl":
                        add_tabicl_spans(axs[i])

                mean_df = sub_df.groupby("Layers_shifted", as_index=False)["relative_score"].mean()
                axs[i].scatter(mean_df["Layers_shifted"], mean_df["relative_score"],
                               s=4, color=colors[m], zorder=99)

            if metric != "prediction_entropy":
                axs[i].axhline(y=1, color='grey', linestyle='--', linewidth=0.5,
                               label='Full model', zorder=0)

            axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
            axs[i].set_xlabel("")
            axs[i].set_ylabel("")
            handles, labels = axs[i].get_legend_handles_labels()
            axs[i].get_legend().remove()
            skip_xtick_labels(axs[i], model)

        axs[-1].set_ylim(*ylim)
        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel(ylabel)

        plt.savefig(f"{directory}/layer_interventions_{benchmark_name}{filename_suffix}.pdf",
                    bbox_inches='tight')
        plt.close()
        save_legend(handles, labels,
                    f"{directory}/layer_interventions_{benchmark_name}{filename_suffix}_legend.pdf")


# ── Public plot functions ─────────────────────────────────────────────────────
def plot_layer_interventions_roc_auc():
    _plot_interventions(
        metric="roc_auc",
        ylabel="Normalized performance (multiclass ROC-AUC)",
        ylim=(0.5, 1.1),
        filename_suffix="",
    )


def plot_layer_interventions_entropy():
    _plot_interventions(
        metric="prediction_entropy",
        ylabel="Prediction entropy",
        ylim=(0.0, 1.2),
        filename_suffix="_prediction_entropy",
    )


if __name__ == "__main__":
    plot_layer_interventions_roc_auc()
    plot_layer_interventions_entropy()
    print("Done.")
