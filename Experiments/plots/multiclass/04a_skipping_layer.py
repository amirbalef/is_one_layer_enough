import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.scale as mscale
import matplotlib.transforms as mtransforms
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

# ── Configuration ─────────────────────────────────────────────────────────────
c_type = "c2"
config = c_type

model_configs = {}
model_configs["tabpfn_v1"] = ["c0"] + [c_type + "_p" + str(i) for i in range(12)]
model_configs["tabpfn_v2"] = ["c0"] + [c_type + "_p" + str(i) for i in range(12)]
model_configs["tabpfn_v2_5"] = ["c0"] + [c_type + "_p" + str(i) for i in range(24)]
model_configs["tabicl"] = (["c0"] + [c_type + "_p" + str(i) for i in range(12)] +
                            [c_type + "_r" + str(i) for i in range(3)] +
                            [c_type + "_c" + str(i) for i in range(3)])
model_configs["limix_2m"] = ["c0"] + [c_type + "_p" + str(i) for i in range(12)]
model_configs["limix_16m"] = ["c0"] + [c_type + "_p" + str(i) for i in range(12)]

display_model_names = get_display_model_names()
benchmarks = ["TabArena"]

# ── Layer ordering ─────────────────────────────────────────────────────────────
order = {}
layer_type_map = {}
for i in range(3):
    order[f"{c_type}_c{i}"] = f"$C_{i+1}$"
    layer_type_map[f"{c_type}_c{i}"] = "Column embedder"
for i in range(3):
    order[f"{c_type}_r{i}"] = f"$R_{i+1}$"
    layer_type_map[f"{c_type}_r{i}"] = "Row interactor"
for i in range(24):
    order[f"{c_type}_p{i}"] = f"${i+1}$"
    layer_type_map[f"{c_type}_p{i}"] = "ICL predictor"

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

# ── Custom y-scale ─────────────────────────────────────────────────────────────
class TopStretchScale(mscale.ScaleBase):
    name = 'topstretch'

    def __init__(self, axis, *, p=0.5):
        super().__init__(axis)
        self.p = p

    def get_transform(self):
        return self.TopStretchTransform(self.p)

    def set_default_locators_and_formatters(self, axis):
        pass

    class TopStretchTransform(mtransforms.Transform):
        input_dims = output_dims = 1
        is_separable = True

        def __init__(self, p):
            super().__init__()
            self.p = p

        def transform_non_affine(self, y):
            y = np.asarray(y) - 0.001
            return 1 - (1 - y) ** self.p

        def inverted(self):
            return TopStretchScale.InvertedTopStretchTransform(self.p)

    class InvertedTopStretchTransform(mtransforms.Transform):
        input_dims = output_dims = 1
        is_separable = True

        def __init__(self, p):
            super().__init__()
            self.p = p

        def transform_non_affine(self, y):
            return 1 - (1 - y) ** (1 / self.p)


mscale.register_scale(TopStretchScale)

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


def compute_entropy(y_proba):
    y_proba = np.asarray(y_proba)
    eps = 1e-12
    y_proba = np.clip(y_proba, eps, 1.0)
    return -np.sum(y_proba * np.log(y_proba), axis=1).mean()


df["prediction_entropy"] = Parallel(n_jobs=-1)(
    delayed(compute_entropy)(p) for p in df["y_pred_proba"]
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_order(c_type, model_name):
    _order = {}
    _layer_type = {}
    if model_name == "tabicl":
        for i in range(12):
            _order[f"layer_{i}_predictor"] = i + 7
            _layer_type[f"{c_type}_p{i}"] = i + 7
    else:
        for i in range(24):
            _order[f"layer_{i}"] = i + 1
            _layer_type[f"{c_type}_p{i}"] = i + 1
    _layer_type["main"] = "Full model"
    return _order, _layer_type


def skip_xtick_labels(ax, model):
    step = 3 if model == "tabpfn_v2_5" else 2
    for j, label in enumerate(ax.get_xticklabels()):
        if j % step != 0:
            label.set_visible(False)


# ── Plot: per-benchmark skipping ──────────────────────────────────────────────
def plot_skipping_per_benchmark():
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    metric = "roc_auc"
    colors = ["#0072B2", "#D55E00", "#009E73"]

    cols = 3
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True,
                          sharey=True, figsize=size)
    axs = axs.flatten()

    handles, labels = [], []

    for b, benchmark_name in enumerate(benchmarks):
        for i, model in enumerate(model_configs.keys()):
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
            sub_df_main = sub_df[sub_df['base_config'] == "c0"].copy()
            sub_df = sub_df[sub_df['base_config'] == config]

            sub_df_main["relative_score"] = sub_df_main["relative_score"].clip(lower=0.5)
            merged = sub_df.merge(sub_df_main, on='dataset', suffixes=('', '_main'))
            merged['relative_score'] = merged['relative_score'] / merged['relative_score_main']
            sub_df = merged

            sub_df['Layers'] = sub_df['config'].map(order)
            sub_df = sub_df.set_index('Layers').loc[
                [order[c] for c in order.keys() if c in sub_df['config'].unique()]
            ].reset_index()

            line_sorted = sorted(
                [int(x) for x in sub_df['dataset'].unique()],
                key=lambda x: all_tasks[x]['samples'], reverse=True
            )

            sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score",
                         color=colors[b], style="dataset", style_order=line_sorted,
                         markers=True, dashes=False, linewidth=0.5, markersize=2,
                         alpha=0.1, legend='')
            sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score",
                         markers=True, dashes=False, markersize=4, linewidth=1.5,
                         legend=True, estimator="mean", errorbar=None,
                         color=colors[b], label=benchmark_name)

            axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
            axs[i].set_xlabel("")
            axs[i].set_ylabel("")
            handles, labels = axs[i].get_legend_handles_labels()
            axs[i].get_legend().remove()
            skip_xtick_labels(axs[i], model)

    axs[-1].set_ylim(0.5, 1.1)
    f.supxlabel("Layers (in forward-pass order)")
    f.supylabel("Normalized performance (multiclass ROC-AUC)")

    directory = "../results/paper/multiclass/"
    os.makedirs(directory, exist_ok=True)
    plt.savefig(f"{directory}/{config}_skipping_layer_benchmarks.pdf", bbox_inches='tight')
    plt.close()

    unique = {}
    for h, l in zip(handles, labels):
        if l not in unique:
            unique[l] = h
    fig = plt.figure()
    fig.legend(handles=list(unique.values()), labels=list(unique.keys()),
               loc="center", frameon=False, ncol=8)
    fig.canvas.draw()
    fig.savefig(f"{directory}/{config}_skipping_layer_benchmarks_legend.pdf", bbox_inches='tight')
    plt.close()


# ── Plot: finetuned decoder (with TopStretchScale) ────────────────────────────
def plot_skipping_finetuned():
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    metric = "roc_auc"
    colors = ["#1f77b4", "#000000"]
    cmap = LinearSegmentedColormap.from_list("my_gradient",
                                             ["#1f77b4", "#2ca02c", "#ff7f0e"])

    cols = 3
    n_cols = min(cols, len(model_configs))
    n_rows = int(np.ceil(len(model_configs) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)

    directory = "../results/paper/multiclass/"
    os.makedirs(directory, exist_ok=True)

    for benchmark_name in benchmarks + ["all"]:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True,
                              sharey=True, figsize=size)
        axs = axs.flatten()

        for i, model in enumerate(model_configs.keys()):
            if benchmark_name == "all":
                sub_df = df[(df["task_type"] == task_types) & (df["model"] == model)].copy()
            else:
                sub_df = df[(df['benchmark'] == benchmark_name) &
                            (df["task_type"] == task_types) &
                            (df["model"] == model)].copy()

            sub_df = sub_df.groupby(
                ["probing", "layer", "dataset", "base_config", "config"], as_index=False
            ).agg(relative_score=(metric, "mean"))

            _order, _layer_type = get_order(c_type, model)
            sub_df['layers'] = sub_df['layer'].map(_order).astype("Int64")

            sub_df_main = sub_df[
                (sub_df['base_config'] == "c0") &
                (sub_df['layer'] == "main") &
                (sub_df["probing"] == "decoder")
            ].copy()
            sub_df_c0 = sub_df[
                (sub_df['base_config'] == "c0") &
                (sub_df['layer'] != "main") &
                (sub_df["probing"] == "finetuned_decoder")
            ].copy()
            sub_df = sub_df[
                (sub_df['base_config'] == config) &
                (sub_df["probing"] == "finetuned_decoder")
            ]

            sub_df_main["relative_score"] = sub_df_main["relative_score"].clip(lower=0.5)

            merged = sub_df_c0.merge(sub_df_main, on=['dataset'], suffixes=('', '_main'))
            merged['relative_score'] = merged['relative_score'] / merged['relative_score_main']
            sub_df_c0 = merged

            merged = sub_df.merge(sub_df_main, on=['dataset'], suffixes=('', '_main'))
            merged['relative_score'] = merged['relative_score'] / merged['relative_score_main']
            sub_df = merged
            sub_df['configs'] = sub_df['config'].map(_layer_type).astype("Int64")
            sub_df = sub_df[sub_df["layers"] >= sub_df["configs"]]
            if model == "tabicl":
                sub_df_c0["layers"] = sub_df_c0["layers"] - 6

            sns.lineplot(ax=axs[i], data=sub_df_c0, x="layers", y="relative_score",
                         markers=True, dashes=False, markersize=4, linewidth=1.5,
                         legend=True, estimator="mean", errorbar=None,
                         color=colors[1], label=config, alpha=0.8)

            mean_df = sub_df_c0.groupby("layers", as_index=False)["relative_score"].mean()
            mean_df = mean_df.sort_values("layers")
            x_c0 = mean_df["layers"].values
            y_c0 = mean_df["relative_score"].values

            configs_list = sorted(sub_df["configs"].unique())
            gcolors = cmap(np.linspace(0, 1, len(configs_list)))

            for c_c, c in enumerate(configs_list):
                sub_sub_df = sub_df[sub_df["configs"] == c].copy()
                sub_sub_df["layers"] = sub_sub_df["layers"] + 1
                if model == "tabicl":
                    sub_sub_df["layers"] = sub_sub_df["layers"] - 6

                sns.lineplot(ax=axs[i], data=sub_sub_df, x="layers", y="relative_score",
                             linestyle="-", markers=True, dashes=False, markersize=4,
                             linewidth=1, legend=True, estimator="mean", errorbar=None,
                             color=gcolors[c_c], label=c, alpha=0.5)

                mean_df2 = sub_sub_df.groupby("layers", as_index=False)["relative_score"].mean()
                mean_df2 = mean_df2.sort_values("layers")
                x = mean_df2["layers"].values
                y = mean_df2["relative_score"].values

                axs[i].plot([x_c0[c_c], x[0]], [y_c0[c_c], y[0]],
                            linestyle="--", marker="x", markevery=[0],
                            markeredgecolor="red", markerfacecolor="red",
                            markeredgewidth=0.3, markersize=3,
                            linewidth=2.0, color=gcolors[c_c], alpha=1.0)
                axs[i].plot([x_c0[c_c], x[0]], [y_c0[c_c], y[0]],
                            linestyle="-", markeredgewidth=0.3, markersize=0.5,
                            linewidth=0.2, color=colors[1], alpha=1.0)

            axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
            axs[i].set_xlabel("")
            axs[i].set_ylabel("")
            axs[i].get_legend().remove()

            axs[i].set_xticks(range(1, len(configs_list) + 1))
            skip_xtick_labels(axs[i], model)

        axs[-1].set_yscale("topstretch", p=0.5)
        axs[-1].set_ylim(0.2, 1.00)

        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Normalized performance (multiclass ROC-AUC)")

        plt.savefig(f"{directory}/{config}_skipping_layer_{benchmark_name}.pdf",
                    bbox_inches='tight')
        plt.close()


# ── Plot: self-repair scatter ─────────────────────────────────────────────────
def plot_skipping_self_repair():
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    metric = "roc_auc"
    cmap = LinearSegmentedColormap.from_list("my_gradient",
                                             ["#1f77b4", "#2ca02c", "#ff7f0e"])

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

        for i, model in enumerate(model_configs.keys()):
            sub_df = df[
                (df['benchmark'] == benchmark_name) &
                (df["task_type"] == task_types) &
                (df["model"] == model)
            ].copy()
            sub_df = sub_df.groupby(
                ["probing", "layer", "dataset", "base_config", "config"], as_index=False
            ).agg(relative_score=(metric, "mean"))

            _order, _layer_type = get_order(c_type, model)
            sub_df['layers'] = sub_df['layer'].map(_order).astype("Int64")
            sub_df_main = sub_df[
                (sub_df['base_config'] == "c0") &
                (sub_df['layer'] == "main") &
                (sub_df["probing"] == "decoder")
            ].copy()
            sub_df_c0 = sub_df[
                (sub_df['base_config'] == "c0") &
                ((sub_df["probing"] == "finetuned_decoder") |
                 ((sub_df['layer'] == "main") & (sub_df["probing"] == "decoder")))
            ].copy()
            sub_df = sub_df[
                (sub_df['base_config'] == config) &
                ((sub_df["probing"] == "finetuned_decoder") |
                 ((sub_df['layer'] == "main") & (sub_df["probing"] == "decoder")))
            ]
            sub_df_main["relative_score"] = sub_df_main["relative_score"].clip(lower=0.5)
            merged = sub_df_c0.merge(sub_df_main, on=['dataset'], suffixes=('', '_main'))
            merged['relative_score'] = merged['relative_score'] / merged['relative_score_main']
            sub_df_c0 = merged
            merged = sub_df.merge(sub_df_main, on=['dataset'], suffixes=('', '_main'))
            merged['relative_score'] = merged['relative_score'] / merged['relative_score_main']
            sub_df = merged
            sub_df['configs'] = sub_df['config'].map(_layer_type).astype("Int64")

            sub_df_diff_main = sub_df[sub_df["layer"] == "main"].merge(
                sub_df_c0[sub_df_c0["layer"] == "main"][["dataset", "relative_score"]].rename(
                    columns={"relative_score": "relative_score_base"}),
                on=["dataset"], how="left"
            )
            sub_df_diff_main["delta_relative_score"] = (
                sub_df_diff_main["relative_score"] - sub_df_diff_main["relative_score_base"]
            )
            sub_df_diff_main = sub_df_diff_main[["configs", "dataset", "delta_relative_score"]]
            sub_df_diff_main = sub_df_diff_main.rename(
                columns={"configs": "layers", "delta_relative_score": "final_diff"}
            )
            sub_df_diff_main = sub_df_diff_main.dropna(subset=['layers', 'dataset', 'final_diff'])

            sub_diff_m = sub_df[sub_df["layers"] == sub_df["configs"]]
            sub_df_c0_m = sub_df_c0.copy()
            sub_df_c0_m["layers"] = sub_df_c0_m["layers"] - 1

            sub_diff_m = sub_diff_m.merge(
                sub_df_c0_m[["dataset", "layers", "relative_score"]].rename(
                    columns={"relative_score": "relative_score_base"}),
                on=["dataset", "layers"], how="left"
            )
            sub_diff_m["delta_relative_score"] = (
                sub_diff_m["relative_score"] - sub_diff_m["relative_score_base"]
            )
            sub_diff_m = sub_diff_m.merge(
                sub_df_diff_main, on=["dataset", "layers"], how="left"
            )
            sub_diff_m = sub_diff_m.rename(
                columns={"delta_relative_score": "immediate_diff"}
            )
            sub_diff_m = sub_diff_m.dropna(
                subset=['layers', 'immediate_diff', 'final_diff']
            )
            sub_diff_m['layers_numeric'] = sub_diff_m['layers'].astype(float)

            sns.scatterplot(ax=axs[i], data=sub_diff_m, x="immediate_diff",
                            y="final_diff", hue="layers_numeric", palette=cmap,
                            alpha=1.0, s=10, marker="o")

            axs[i].axhline(0, color="gray", linestyle="--", linewidth=0.5)
            axs[i].axvline(0, color="gray", linestyle="--", linewidth=0.5)
            axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
            axs[i].set_xlabel("")
            axs[i].set_ylabel("")
            axs[i].get_legend().remove()

        f.supxlabel("Performance difference immediately after layer ablation")
        f.supylabel("Difference in final performance")

        plt.savefig(f"{directory}/{config}_self_repair_skipping_layer_{benchmark_name}.pdf",
                    bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    plot_skipping_per_benchmark()
    plot_skipping_finetuned()
    plot_skipping_self_repair()
    print("Done.")
