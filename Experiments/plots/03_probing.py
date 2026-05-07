import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

# ── Configuration ────────────────────────────────────────────────────────────
c_type = "c1"
config = c_type

model_configs = {}
model_configs["tabpfn_v1"] = ["c1"]
model_configs["tabpfn_v2"] = ["c1"]
model_configs["tabpfn_v2_5"] = ["c1"]
model_configs["tabicl"] = ["c1"]
model_configs["limix_2m"] = ["c1"]
model_configs["limix_16m"] = ["c1"]

display_model_names = get_display_model_names()
benchmarks = ["PMLBmini", "TabArena"]

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}
for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark)
    df, task_id_with_errors = load_results(
        tasks, model_configs,
        results_dir=f'../results/c1/{benchmark}/',
        layerwise_probing=True,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df = df[~df['dataset'].isin(task_id_with_errors)]
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)
df = pd.concat(dfs, ignore_index=True)

# ── Layer ordering ────────────────────────────────────────────────────────────
order = {f"layer_0_encoder": "Input encoder"}
layer_type = {f"layer_0_encoder": "Input encoder"}
for i in range(3):
    order[f"layer_{i}_col"] = f"Col ({i+1})"
    layer_type[f"{config}_c{i}"] = "Column embedder"
for i in range(3):
    order[f"layer_{i}_row"] = f"Row ({i+1})"
    layer_type[f"{config}_r{i}"] = "Row interactor"
for i in range(24):
    order[f"layer_{i}"] = f"ICL ({i+1})"
    layer_type[f"{config}_p{i}"] = "ICL predictor"
for i in range(12):
    order[f"layer_{i}_predictor"] = f"ICL ({i+1})"
    layer_type[f"{config}_p{i}"] = "ICL predictor"
layer_type["main"] = "Full model"

# ── Shared settings ───────────────────────────────────────────────────────────
RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 15,
    "font.size": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "axes.titlesize": 18,
    "figure.labelsize": 18,
    "figure.dpi": 600,
}

task_types = "binary"
metric = "roc_auc"
cols = 3


# ── Plot 1: Probing heatmaps ─────────────────────────────────────────────────
def plot_probing_heatmaps():
    plt.rcParams.update(RCPARAMS)
    models = list(model_configs.keys())
    n_cols = min(cols, len(models))
    n_rows = int(np.ceil(len(models) / n_cols))
    size = (1.5 * cols * n_cols, 1.5 * cols * n_rows)
    probings = ['logistic_regression', 'model_decoder', 'KNN', 'LDA']

    for benchmark_name in benchmarks + ["all"]:
        for probing in probings:
            f, axs = plt.subplots(
                n_rows, n_cols,
                gridspec_kw={'width_ratios': [4] * n_cols},
                sharey=False,
                figsize=size,
            )
            axs = axs.flatten()
            plt.subplots_adjust(wspace=0.2, hspace=0.2)

            if benchmark_name == "all":
                sub_df_base_main = df[(df['base_config'] == "c1") & (df["task_type"] == task_types) & (df["layer"] == "main")].copy()
                sub_df_all = df[(df['config'] == config) & (df["task_type"] == task_types) & (df["probing"] == probing)].copy()
            else:
                sub_df_base_main = df[(df['benchmark'] == benchmark_name) & (df['base_config'] == "c1") & (df["task_type"] == task_types) & (df["layer"] == "main")].copy()
                sub_df_all = df[(df['benchmark'] == benchmark_name) & (df['config'] == config) & (df["task_type"] == task_types) & (df["probing"] == probing)].copy()

            sub_df_base_main = df[(df['base_config'] == "c1") & (df["task_type"] == task_types) & (df["layer"] == "main")].copy()
            sub_df_base_main = sub_df_base_main.groupby(["model", "dataset", "fold"], as_index=False).agg({metric: 'mean'})
            sub_df_base_main = sub_df_base_main.rename(columns={metric: 'mean_per_fold_baseline'})
            mean_dataset_base_main = sub_df_base_main.groupby(["model", "dataset"], as_index=False).agg({'mean_per_fold_baseline': 'mean'})
            mean_dataset_base_main = mean_dataset_base_main.rename(columns={'mean_per_fold_baseline': 'mean_per_dataset_baseline'})

            sub_df_all = sub_df_all.groupby(["model", "dataset", "layer", "layer_against", "fold"], as_index=False).agg({metric: 'mean'})
            sub_df_all = sub_df_all.rename(columns={metric: 'mean_per_fold'})
            mean_dataset = sub_df_all.groupby(["model", "dataset", "layer", "layer_against"], as_index=False).agg({'mean_per_fold': 'mean'})
            mean_dataset = mean_dataset.rename(columns={'mean_per_fold': 'mean_per_dataset'})

            merged = mean_dataset.merge(mean_dataset_base_main, on=["model", 'dataset'], suffixes=('', '_main'))
            merged["mean_per_dataset_baseline_clip"] = merged["mean_per_dataset_baseline"].clip(lower=0.5)
            merged['relative_score'] = merged['mean_per_dataset'] / merged['mean_per_dataset_baseline_clip']

            vmin = merged['relative_score'].quantile(q=0.05)
            vmax = merged['relative_score'].quantile(q=0.95)

            for i, model in enumerate(models):
                sub_df = merged[merged["model"] == model].copy()
                sub_df['Layers (train)'] = merged['layer'].map(order)
                layer_order = [order[c] for c in order.keys() if c in sub_df['layer'].unique()]
                sub_df['Layers (test)'] = sub_df['layer_against'].map(order)
                layer_against_order = [order[c] for c in order.keys() if c in sub_df['layer_against'].unique()]

                heatmap_data = sub_df.groupby(['Layers (train)', 'Layers (test)'])["relative_score"].mean().unstack()
                heatmap_data = heatmap_data.reindex(index=layer_order, columns=layer_against_order)

                sns.heatmap(heatmap_data, cmap="vlag", ax=axs[i], cbar=False, vmin=vmin, vmax=vmax)
                axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
                axs[i].set_ylabel("")
                axs[i].set_xlabel("")
                axs[i].set_xticklabels([])
                axs[i].set_yticklabels([])
                axs[i].set_axis_off()

            f.supxlabel("Layers (test set from the embeddings of the query) \n     →", y=0.04)
            f.supylabel("Layers (train set from the embeddings of the query)\n                                        ←", x=0.08)

            is_main = benchmark_name == "all" and probing == 'logistic_regression'
            directory = "./results/paper/" + ("" if is_main else "app/c1/")
            os.makedirs(directory, exist_ok=True)
            plt.savefig(f"{directory}/{config}_{benchmark_name}_{probing}_{metric}.pdf", bbox_inches='tight')
            plt.close()

            # Save colorbar separately
            im = axs[0].collections[0]
            fig_cbar, ax_cbar = plt.subplots(figsize=(0.2, 6))
            fig_cbar.colorbar(im, cax=ax_cbar)
            ax_cbar.set_frame_on(False)
            fig_cbar.savefig(f"{directory}/{config}_{benchmark_name}_{probing}_{metric}_colorbar.pdf", bbox_inches='tight')
            plt.close()


# ── Plot 2: Similarity heatmaps (CKA + cosine) ───────────────────────────────
def plot_similarity_heatmaps():
    plt.rcParams.update(RCPARAMS)
    models = list(model_configs.keys())
    metrics_sim = ["linear_cka", "cosine_similarity"]
    n_cols = min(cols, len(models))
    n_rows = int(np.ceil(len(models) / n_cols))
    size = (1.5 * cols * n_cols, 1.5 * cols * n_rows)

    for benchmark_name in benchmarks + ["all"]:
        f, axs = plt.subplots(
            n_rows, n_cols,
            gridspec_kw={'width_ratios': [4] * n_cols},
            sharey=False,
            figsize=size,
        )
        axs = axs.flatten()
        plt.subplots_adjust(wspace=0.2, hspace=0.2)

        for i, model in enumerate(models):
            heatmap_datas = []
            for m, sim_metric in enumerate(metrics_sim):
                if benchmark_name == "all":
                    sub_df = df[(df['config'] == config) & (df["task_type"] == task_types) & (df["model"] == model) & (df[sim_metric].notna())].copy()
                else:
                    sub_df = df[(df['benchmark'] == benchmark_name) & (df['config'] == config) & (df["task_type"] == task_types) & (df["model"] == model) & (df[sim_metric].notna())].copy()

                sub_df = sub_df.groupby(["dataset", "layer", "layer_against", "fold"], as_index=False).agg({sim_metric: 'mean'})
                sub_df = sub_df.rename(columns={sim_metric: 'mean_per_fold'})
                sub_df = sub_df.groupby(["layer", "layer_against"], as_index=False).agg({'mean_per_fold': 'mean'})
                sub_df = sub_df.rename(columns={'mean_per_fold': 'relative_score'})

                sub_df['Layers (train)'] = sub_df['layer'].map(order)
                layer_order = [order[c] for c in order.keys() if c in sub_df['layer'].unique()]
                sub_df['Layers (test)'] = sub_df['layer_against'].map(order)
                layer_against_order = [order[c] for c in order.keys() if c in sub_df['layer_against'].unique()]

                heatmap_data = sub_df.groupby(['Layers (train)', 'Layers (test)'])["relative_score"].mean().unstack()
                heatmap_data = heatmap_data.reindex(index=layer_order, columns=layer_against_order)
                heatmap_datas.append(heatmap_data)

            mask_upper = pd.DataFrame(
                np.triu(np.ones(heatmap_datas[0].shape, dtype=bool), k=1),
                index=heatmap_datas[0].index, columns=heatmap_datas[0].columns,
            )
            mask_lower = pd.DataFrame(
                np.tril(np.ones(heatmap_datas[1].shape, dtype=bool), k=-1),
                index=heatmap_datas[1].index, columns=heatmap_datas[1].columns,
            )

            sns.heatmap(heatmap_datas[0], mask=mask_upper, cmap="Blues", vmin=0, vmax=1, square=True, cbar=False, ax=axs[i])
            sns.heatmap(heatmap_datas[1], mask=mask_lower, cmap="Blues", vmin=0, vmax=1, square=True, cbar=False, ax=axs[i])

            n = heatmap_datas[0].shape[0]
            axs[i].plot(np.arange(n + 1), np.arange(n + 1), color="White", lw=1)

            axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
            axs[i].set_ylabel("")
            axs[i].set_xlabel("")
            axs[i].set_xticklabels([])
            axs[i].set_yticklabels([])
            axs[i].set_axis_off()

            if i == 0:
                triangle_upper = Polygon(
                    [[0, 1], [1, 1], [1, 0]],
                    transform=axs[i].transAxes,
                    facecolor="none", edgecolor="red", alpha=0.8, linewidth=6,
                )
                axs[i].add_patch(triangle_upper)
                axs[i].text(1.05, 0.7, "Linear CKA similarity", transform=axs[i].transAxes,
                            ha="center", va="center", rotation=-90, color="red")

                triangle_lower = Polygon(
                    [[0, 0], [1 - 0.02, 0], [0, 1 - 0.02]],
                    transform=axs[i].transAxes,
                    facecolor="none", edgecolor="green", alpha=0.8, linewidth=6,
                )
                axs[i].add_patch(triangle_lower)
                axs[i].text(0.25, -0.05, "Cosine similarity", transform=axs[i].transAxes,
                            ha="center", va="center", rotation=0, color="green")

        f.supxlabel("Layers \n →", y=0.04)
        f.supylabel("Layers \n    ←", x=0.08)

        directory = "./results/paper/" + ("" if benchmark_name == "all" else "app/")
        os.makedirs(directory, exist_ok=True)
        plt.savefig(f"{directory}/{config}_{benchmark_name}_similarity.pdf", bbox_inches='tight')
        plt.close()

        # Save colorbar
        im = axs[0].collections[0]
        fig_cbar, ax_cbar = plt.subplots(figsize=(0.2, 6))
        fig_cbar.colorbar(im, cax=ax_cbar)
        ax_cbar.set_frame_on(False)
        fig_cbar.savefig(f"{directory}/{config}_{benchmark_name}_similarity_colorbar.pdf", bbox_inches='tight')
        plt.close()


# ── Plot 3: Probing line plots ────────────────────────────────────────────────
def plot_probing_lineplots():
    rcparams = {
        **RCPARAMS,
        "axes.labelsize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
    plt.rcParams.update(rcparams)
    models = list(model_configs.keys())
    n_cols = min(cols, len(models))
    n_rows = int(np.ceil(len(models) / n_cols))
    size = (0.8 * cols * n_cols + 1, 0.8 * cols * n_rows)
    probings = ['logistic_regression', 'model_decoder', 'KNN', 'LDA']
    colors_probe = ["#0072B2", "#D55E00", "#56B4E9", "#009E73"]

    for benchmark_name in ["all"]:
        f, axs = plt.subplots(n_rows, n_cols, constrained_layout=True, sharey=True, figsize=size)
        if n_cols == 1:
            axs = [axs]
        else:
            axs = axs.flatten()
        handles, labels = [], []

        # We need line_sorted from a completed sub_df; compute it after first pass
        line_sorted = None

        for i, model in enumerate(models):
            for m, probing in enumerate(probings):
                display_name = probing
                if benchmark_name == "all":
                    sub_df = df[(df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()
                else:
                    sub_df = df[(df['benchmark'] == benchmark_name) & (df['base_config'] == config) & (df["task_type"] == task_types) & (df["model"] == model)].copy()

                sub_df = sub_df.groupby(["dataset", "probing", "layer", "layer_against"], as_index=False).agg(
                    relative_score=(metric, "mean")
                )
                sub_df = sub_df[sub_df["probing"] == probing]
                sub_df = sub_df[sub_df["layer"] == sub_df["layer_against"]].copy()
                sub_df['Layers'] = sub_df['layer'].map(order)
                sub_df['Type'] = sub_df['layer'].map(layer_type)

                if line_sorted is None and len(sub_df) > 0:
                    line_sorted = sorted([int(x) for x in sub_df['dataset'].unique()], key=lambda x: all_tasks[x]['samples'], reverse=True)

                if line_sorted:
                    sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", color=colors_probe[m],
                                 style="dataset", style_order=line_sorted, markers=True, dashes=False,
                                 linewidth=0.25, markersize=2, alpha=0.1, legend='')
                sns.lineplot(ax=axs[i], data=sub_df, x="Layers", y="relative_score", markers=True, dashes=False,
                             markersize=4, linewidth=1.5, legend=True, estimator="mean", errorbar=None,
                             color=colors_probe[m], label=display_name)

                axs[i].set_title(f"{display_model_names[model]}", fontsize=16)
                axs[i].set_xlabel("")
                axs[i].set_ylabel("")
                handles, labels = axs[i].get_legend_handles_labels()

            if model == "tabicl":
                axs[i].axvspan(0, 2.49, color="yellow", alpha=0.1, zorder=-99)
                axs[i].text(x=(0 + 2.49) / 2, y=0.48, s="Column embedder", rotation=90, va="center", ha="right",
                            transform=axs[i].get_xaxis_transform(), fontsize=8, alpha=1.0, color="orange")
                axs[i].axvspan(2.51, 5.5, color="orange", alpha=0.1, zorder=-99)
                axs[i].text(x=(2.51 + 5.5) / 2, y=0.5, s="Row-wise interaction", rotation=90, va="center", ha="right",
                            transform=axs[i].get_xaxis_transform(), fontsize=8, alpha=0.7, color="red")

            if i == len(models) - 1:
                axs[i].set_ylim(0.2, 1.1)
                axs[i].get_legend().remove()
            else:
                axs[i].get_legend().remove()

            for j, label in enumerate(axs[i].get_xticklabels()):
                step = 3 if model == "tabpfn_v2_5" else 2
                if j % step != 0:
                    label.set_visible(False)

        f.supxlabel("Layers (in forward-pass order)")
        f.supylabel("Normalized performance (ROC-AUC)")

        directory = "./results/paper/all/n/"
        os.makedirs(directory, exist_ok=True)
        plt.savefig(f"{directory}/{config}_early_exit_{benchmark_name}.pdf", bbox_inches='tight')
        plt.close()

        unique = {}
        for handle, label in zip(handles, labels):
            if label not in unique:
                unique[label] = handle
        legend_fig = plt.figure()
        legend_fig.legend(handles=list(unique.values()), labels=list(unique.keys()),
                          loc="center", frameon=False, ncol=8)
        legend_fig.canvas.draw()
        legend_fig.savefig(f"{directory}/{config}_early_exit_{benchmark_name}_legend.pdf", bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    plot_probing_heatmaps()
    plot_similarity_heatmaps()
    plot_probing_lineplots()
    print("Done.")
