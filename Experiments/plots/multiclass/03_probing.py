import sys
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.append("..")
from exp_utils import get_all_tasks, load_results, get_display_model_names

# ── Configuration ─────────────────────────────────────────────────────────────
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
benchmarks = ["TabArena"]

# ── Layer ordering ─────────────────────────────────────────────────────────────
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

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
all_tasks = {}

for benchmark in benchmarks:
    tasks = get_all_tasks(benchmark=benchmark, task_type="multiclass")
    df, task_id_with_errors = load_results(
        tasks, model_configs,
        results_dir=f'../../results/multiclass_c1/{benchmark}/',
        layerwise_probing=True,
        raw_predictions=True,
    )
    print(benchmark, " -> tasks with errors:", task_id_with_errors)
    df['benchmark'] = benchmark
    dfs.append(df)
    all_tasks.update(tasks)

df = pd.concat(dfs, ignore_index=True)


# ── Plot: probing heatmaps ────────────────────────────────────────────────────
def plot_probing_heatmaps():
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    metric = "balanced_accuracy"
    models = list(model_configs.keys())
    probings = ['logistic_regression', 'model_decoder', 'KNN', 'LDA']

    cols = 3
    n_cols = min(cols, len(models))
    n_rows = int(np.ceil(len(models) / n_cols))
    size = (1.5 * cols * n_cols, 1.5 * cols * n_rows)

    directory = "../results/paper/multiclass/"
    os.makedirs(directory, exist_ok=True)

    for benchmark_name in benchmarks:
        for probing in probings:
            f, axs = plt.subplots(n_rows, n_cols,
                                  gridspec_kw={'width_ratios': [4] * n_cols},
                                  sharey=False, figsize=size)
            axs = axs.flatten()
            plt.subplots_adjust(wspace=0.2, hspace=0.2)

            sub_df_base_main = df[
                (df['base_config'] == "c1") &
                (df["task_type"] == task_types) &
                (df["layer"] == "main")
            ].copy()
            sub_df_all = df[
                (df['benchmark'] == benchmark_name) &
                (df['config'] == config) &
                (df["task_type"] == task_types) &
                (df["probing"] == probing)
            ].copy()

            sub_df_base_main = sub_df_base_main.groupby(
                ["model", "dataset", "fold"], as_index=False
            ).agg({metric: 'mean'})
            sub_df_base_main = sub_df_base_main.rename(
                columns={metric: 'mean_per_fold_baseline'}
            )
            mean_dataset_base_main = sub_df_base_main.groupby(
                ["model", "dataset"], as_index=False
            ).agg({'mean_per_fold_baseline': 'mean'})
            mean_dataset_base_main = mean_dataset_base_main.rename(
                columns={'mean_per_fold_baseline': 'mean_per_dataset_baseline'}
            )

            sub_df_all = sub_df_all.groupby(
                ["model", "dataset", "layer", "layer_against", "fold"],
                as_index=False
            ).agg({metric: 'mean'})
            sub_df_all = sub_df_all.rename(columns={metric: 'mean_per_fold'})
            mean_dataset = sub_df_all.groupby(
                ["model", "dataset", "layer", "layer_against"], as_index=False
            ).agg({'mean_per_fold': 'mean'})
            mean_dataset = mean_dataset.rename(columns={'mean_per_fold': 'mean_per_dataset'})
            merged = mean_dataset.merge(mean_dataset_base_main, on=["model", 'dataset'],
                                        suffixes=('', '_main'))
            merged["mean_per_dataset_baseline_clip"] = merged["mean_per_dataset_baseline"].clip(lower=0.5)
            merged['relative_score'] = merged['mean_per_dataset'] / merged['mean_per_dataset_baseline_clip']

            vmin = merged['relative_score'].quantile(q=0.05)
            vmax = merged['relative_score'].quantile(q=0.95)

            for i, model in enumerate(models):
                sub_df = merged[merged["model"] == model].copy()
                sub_df['Layers (train)'] = sub_df['layer'].map(order)
                layer_order = [order[c] for c in order.keys() if c in sub_df['layer'].unique()]
                sub_df['Layers (test)'] = sub_df['layer_against'].map(order)
                layer_against_order = [order[c] for c in order.keys()
                                       if c in sub_df['layer_against'].unique()]

                heatmap_data = sub_df.groupby(
                    ['Layers (train)', 'Layers (test)']
                )["relative_score"].mean().unstack()
                heatmap_data = heatmap_data.reindex(index=layer_order,
                                                     columns=layer_against_order)

                sns.heatmap(heatmap_data, cmap="vlag", ax=axs[i],
                            cbar=False, vmin=vmin, vmax=vmax)
                axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
                axs[i].set_ylabel("")
                axs[i].set_xlabel("")
                axs[i].set_xticklabels([])
                axs[i].set_yticklabels([])
                axs[i].set_axis_off()

            f.supxlabel("Layers (test set from the embeddings of the query) \n     →", y=0.04)
            f.supylabel("Layers (train set from the embeddings of the query)\n                                        ←", x=0.08)

            plt.savefig(
                f"{directory}/{config}_{benchmark_name}_{probing}_{metric}.pdf",
                bbox_inches='tight'
            )
            plt.close()

            # Colorbar
            im = axs[0].collections[0]
            fig_cbar, ax_cbar = plt.subplots(figsize=(0.2, 6))
            fig_cbar.colorbar(im, cax=ax_cbar)
            ax_cbar.set_frame_on(False)
            fig_cbar.savefig(
                f"{directory}/{config}_{benchmark_name}_{probing}_{metric}_colorbar.pdf",
                bbox_inches='tight'
            )
            plt.close()


# ── Plot: similarity heatmaps (CKA + cosine) ──────────────────────────────────
def plot_similarity_heatmaps():
    plt.rcParams.update(RCPARAMS)

    task_types = "multiclass"
    metrics = ["linear_cka", "cosine_similarity"]
    models = list(model_configs.keys())

    cols = 3
    n_cols = min(cols, len(models))
    n_rows = int(np.ceil(len(models) / n_cols))
    size = (1.5 * cols * n_cols, 1.5 * cols * n_rows)

    directory = "../results/paper/multiclass/"
    os.makedirs(directory, exist_ok=True)

    for benchmark_name in benchmarks:
        f, axs = plt.subplots(n_rows, n_cols,
                              gridspec_kw={'width_ratios': [4] * n_cols},
                              sharey=False, figsize=size)
        axs = axs.flatten()
        plt.subplots_adjust(wspace=0.2, hspace=0.2)

        for i, model in enumerate(models):
            heatmap_datas = []
            for m, metric in enumerate(metrics):
                sub_df = df[
                    (df['benchmark'] == benchmark_name) &
                    (df['config'] == config) &
                    (df["task_type"] == task_types) &
                    (df["model"] == model) &
                    (df[metric].notna())
                ].copy()
                sub_df = sub_df.groupby(
                    ["dataset", "layer", "layer_against", "fold"], as_index=False
                ).agg({metric: 'mean'})
                sub_df = sub_df.rename(columns={metric: 'mean_per_fold'})
                sub_df = sub_df.groupby(
                    ["layer", "layer_against"], as_index=False
                ).agg({'mean_per_fold': 'mean'})
                sub_df = sub_df.rename(columns={'mean_per_fold': 'relative_score'})

                sub_df['Layers (train)'] = sub_df['layer'].map(order)
                layer_order = [order[c] for c in order.keys() if c in sub_df['layer'].unique()]
                sub_df['Layers (test)'] = sub_df['layer_against'].map(order)
                layer_against_order = [order[c] for c in order.keys()
                                       if c in sub_df['layer_against'].unique()]

                heatmap_data = sub_df.groupby(
                    ['Layers (train)', 'Layers (test)']
                )["relative_score"].mean().unstack()
                heatmap_data = heatmap_data.reindex(index=layer_order,
                                                     columns=layer_against_order)
                heatmap_datas.append(heatmap_data)

            mask_upper = pd.DataFrame(
                np.triu(np.ones(heatmap_datas[0].shape, dtype=bool), k=1),
                index=heatmap_datas[0].index, columns=heatmap_datas[0].columns
            )
            mask_lower = pd.DataFrame(
                np.tril(np.ones(heatmap_datas[1].shape, dtype=bool), k=-1),
                index=heatmap_datas[1].index, columns=heatmap_datas[1].columns
            )

            sns.heatmap(heatmap_datas[0], mask=mask_upper, cmap="Blues",
                        vmin=0, vmax=1, square=True, cbar=False, ax=axs[i])
            sns.heatmap(heatmap_datas[1], mask=mask_lower, cmap="Blues",
                        vmin=0, vmax=1, square=True, cbar=False, ax=axs[i])

            n = heatmap_datas[0].shape[0]
            axs[i].plot(np.arange(n + 1), np.arange(n + 1), color="White", lw=1)

            axs[i].set_title(f"{display_model_names.get(model, model)}", fontsize=16)
            axs[i].set_ylabel("")
            axs[i].set_xlabel("")
            axs[i].set_xticklabels([])
            axs[i].set_yticklabels([])
            axs[i].set_axis_off()

            if i == 0:
                tri_upper = Polygon([[0, 1], [1, 1], [1, 0]],
                                    transform=axs[i].transAxes, facecolor="none",
                                    edgecolor="red", alpha=0.8, linewidth=6)
                axs[i].add_patch(tri_upper)
                axs[i].text(1.05, 0.7, "Linear CKA similarity",
                            transform=axs[i].transAxes, ha="center", va="center",
                            rotation=-90, color="red")

                tri_lower = Polygon([[0, 0], [0.98, 0], [0, 0.98]],
                                    transform=axs[i].transAxes, facecolor="none",
                                    edgecolor="green", alpha=0.8, linewidth=6)
                axs[i].add_patch(tri_lower)
                axs[i].text(0.25, -0.05, "Cosine similarity",
                            transform=axs[i].transAxes, ha="center", va="center",
                            rotation=0, color="green")

        f.supxlabel("Layers \n →", y=0.04)
        f.supylabel("Layers \n    ←", x=0.08)

        plt.savefig(f"{directory}/{config}_{benchmark_name}_similarity.pdf",
                    bbox_inches='tight')
        plt.close()

        # Colorbar
        im = axs[0].collections[0]
        fig_cbar, ax_cbar = plt.subplots(figsize=(0.2, 6))
        fig_cbar.colorbar(im, cax=ax_cbar)
        ax_cbar.set_frame_on(False)
        fig_cbar.savefig(f"{directory}/{config}_{benchmark_name}_similarity_colorbar.pdf",
                         bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    plot_probing_heatmaps()
    plot_similarity_heatmaps()
    print("Done.")
