"""
main_reg.py
-----------
Entry point for running tabular ML probing experiments on regression benchmarks.

Typical usage
-------------
# Run one task with a specific config:
python main_reg.py --task_id 361618 --config tabpfn_v2.config_c0

# Run all tasks in a benchmark with all default models:
python main_reg.py --benchmark TabArena_reg --task_id all --config config_c0
"""

import argparse
import os
import pickle
import warnings
from contextlib import nullcontext
from importlib import import_module

import numpy as np
import openml
import torch
from sklearn.model_selection import train_test_split
from torch.profiler import ProfilerActivity

from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances
from sklearn.preprocessing import KBinsDiscretizer

from util import (
    # seeds & data
    set_seeds,
    load_split_data,
    resolve_task_type,
    # scoring & embeddings
    get_scores,
    embeddings_to_numpy,
    l2_normalize,
    linear_cka,
    LAYER_KEY_PREFIX,
    ENCODER_LAYER_KEY,
    # experiment setup
    determine_repeats_and_folds,
    EvalContext,
    Preprocess,
)

warnings.warn = lambda *a, **kw: None
warnings.filterwarnings("ignore")


# --- Regressor registry (mirrors fine_tuning_exp_reg.py) ------

_REGRESSOR_REGISTRY: dict[str, tuple[str, str]] = {
    "tabpfn_v2":        ("tabpfn_v2",   "TabPFNRegressor"),
    "real_tabpfn_v2":   ("tabpfn_v2",   "TabPFNRegressor"),
    "tabpfn_v2_5":      ("tabpfn_v2_5", "TabPFNRegressor"),
    "real_tabpfn_v2_5": ("tabpfn_v2_5", "TabPFNRegressor"),
    "tabpfn_mix":       ("tabpfn_mix",  "TabPFNMixRegressor"),
    "tabforestpfn":     ("tabpfn_mix",  "TabPFNMixRegressor"),
    "tabforest":        ("tabpfn_mix",  "TabPFNMixRegressor"),
    "limix_2m":         ("limix",       "LimiXRegressor"),
    "limix_16m":        ("limix",       "LimiXRegressor"),
    "mitra":            ("mitra",       "MitraRegressor"),
    "nanotabpfn":       ("nanotabpfn",  "NanoTabPFNRegressor"),
}


def _resolve_regressor_class(model_name: str):
    if "nanotabpfn" in model_name:
        from nanotabpfn import NanoTabPFNRegressor
        return NanoTabPFNRegressor
    if "tabpfn_v2_hpo" in model_name:
        from tabpfn_v2 import TabPFNRegressor
        return TabPFNRegressor

    entry = _REGRESSOR_REGISTRY.get(model_name)
    if entry is None:
        raise ValueError(
            f"Unknown regression model {model_name!r}. "
            f"Available models: {sorted(_REGRESSOR_REGISTRY)}"
        )
    module_name, class_name = entry
    return getattr(import_module(module_name), class_name)


def get_regressor_config_list(config_path: str) -> tuple[list, list]:
    configs = import_module(config_path).generate_config_list()
    regressor_classes = [_resolve_regressor_class(cfg["model"]) for cfg in configs]
    return configs, regressor_classes


# --- Global variables ---

ENABLE_PROFILER = True

# Fill in OpenML regression task IDs for each benchmark suite.
BENCHMARK_TASK_IDS: dict[str, list[int]] = {
    "TabArena_reg": [
        363612, 363615, 363625, 363675, 363698, 363708,
    ],
    "TabArena": [
        363612, 363615, 363625, 363675, 363698, 363708,
    ],
}

DEFAULT_MODELS = ["limix_2m", "limix_16m","tabpfn_v2", "tabpfn_v2_5"]


# --- Layer naming ---

_DEFAULT_LAYER_PARAMS = [ENCODER_LAYER_KEY, {}]


def _layer_params_for_model(model_name: str) -> list:
    return _DEFAULT_LAYER_PARAMS


def _layer_key(param, layer_idx: int) -> str:
    if param == ENCODER_LAYER_KEY:
        return f"{LAYER_KEY_PREFIX}{layer_idx}_{ENCODER_LAYER_KEY}"
    return f"{LAYER_KEY_PREFIX}{layer_idx}"


# --- Regression eval runners (no predict_with_proba, no stratify) ---

def run_standard_eval_reg(clf, X_train, y_train, X_test, y_test) -> dict:
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return {
        "y_pred":      y_pred,
        "test_scores": get_scores("regression", y_test, y_pred),
    }


def run_holdout_eval_reg(clf, X_train, y_train, X_test, y_test, seed: int) -> dict:
    """Split train in half without stratification (regression targets are continuous)."""
    X_part1, X_part2, y_part1, y_part2 = train_test_split(
        X_train, y_train, test_size=0.5, random_state=seed
    )
    clf.fit(X_part1, y_part1)
    y_pred_all = clf.predict(np.concatenate([X_part2, X_test]))
    n = len(y_part2)
    return {
        "y_pred_train":   y_pred_all[:n],
        "train_scores":   get_scores("regression", y_part2, y_pred_all[:n]),
        "y_pred":         y_pred_all[n:],
        "test_scores":    get_scores("regression", y_test, y_pred_all[n:]),
        "_y_train_part1": y_part1,
        "_y_train_part2": y_part2,
    }


def run_transductive_eval_reg(clf, X_train, y_train, X_test, y_test) -> dict:
    clf.fit(X_train, y_train)
    y_pred_all = clf.predict(np.concatenate([X_train, X_test]))
    n = len(y_train)
    return {
        "y_pred_train":   y_pred_all[:n],
        "train_scores":   get_scores("regression", y_train, y_pred_all[:n]),
        "y_pred":         y_pred_all[n:],
        "test_scores":    get_scores("regression", y_test, y_pred_all[n:]),
    }


# --- Result collection ---

def collect_layer_results_reg(
    clf,
    config: dict,
    results: dict,
    layer_store: dict,
    y_train,
    y_test,
    y_train_part1=None,
    y_train_part2=None,
) -> EvalContext:
    """
    Extract per-layer embeddings and predictions from *clf* for a regression task.

    Probabilities are not collected; scores use RMSE only.
    """
    ctx = EvalContext.from_config(config, y_train, y_train_part1, y_train_part2)

    for param in _layer_params_for_model(config["model"]):
        if param == ENCODER_LAYER_KEY:
            embeddings_list         = clf.get_feature_encoder_embeddings()
            preds_list, _           = clf.get_feature_encoder_predictions()
        else:
            embeddings_list         = clf.get_all_layers_embeddings(**param)
            preds_list, _           = clf.get_all_layers_predictions(**param)

        for layer_idx, raw_embeddings in enumerate(embeddings_list):
            layer_key = _layer_key(param, layer_idx)
            # For regression slice_predictions returns (train_pred, test_pred, None, None)
            train_pred, test_pred, _, _ = ctx.slice_predictions(
                preds_list[layer_idx], preds_list[layer_idx]
            )
            emb = ctx.slice_embeddings(raw_embeddings)

            expected = len(ctx.y_train_effective) + len(y_test)
            if len(train_pred) + len(test_pred) != expected or isinstance(emb, str):
                print(
                    f"  Skipping {layer_key}: expected {expected} predictions, "
                    f"got {len(train_pred)} + {len(test_pred)}"
                )
                continue

            layer_store[layer_key] = {
                "embeddings":   emb,
                "y_pred":       test_pred,
                "y_pred_train": train_pred,
            }
            results[layer_key] = {
                "test_scores":  get_scores("regression", y_test,  test_pred),
                "train_scores": get_scores("regression", ctx.y_train_effective, train_pred),
            }

    return ctx


def _subsample(X: np.ndarray, max_samples: int) -> np.ndarray:
    if len(X) <= max_samples:
        return X
    return X[np.random.choice(len(X), max_samples, replace=False)]


def _regression_separation_gap(
    embeddings: np.ndarray,
    y: np.ndarray,
    n_bins: int,
    max_samples_per_bin: int = 100,
) -> dict:
    """
    Compute intra-bin distance, inter-bin distance, and separation gap
    for a given embedding matrix and continuous targets.

    Targets are quantile-binned into *n_bins* pseudo-classes.  For each metric:

    - **intra_bin**: mean of average pairwise distances within each bin.
    - **inter_bin**: mean over all bin pairs (k, l) of the average pairwise
      distance between points in bin k and points in bin l  (user formula).
    - **separation_gap**: inter_bin − intra_bin.
    """
    y = np.asarray(y, dtype="float32")
    disc = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile") # this should be fixed
    bin_labels = disc.fit_transform(y.reshape(-1, 1)).ravel().astype(int)
    actual_bins = np.unique(bin_labels)

    result = {}
    for metric in ("euclidean", "cosine"):
        X = l2_normalize(embeddings) if metric == "cosine" else embeddings

        # ---- intra-bin: avg pairwise within each bin ----
        intra_per_bin = []
        bin_reps = {}   # store subsampled bin arrays for inter-bin reuse
        for b in actual_bins:
            X_b = _subsample(X[bin_labels == b], max_samples_per_bin)
            bin_reps[b] = X_b
            if len(X_b) < 2:
                continue
            D = pairwise_distances(X_b, metric=metric)
            intra_per_bin.append(D[np.triu_indices_from(D, k=1)].mean())
        intra_bin = float(np.mean(intra_per_bin)) if intra_per_bin else 0.0

        # ---- inter-bin: avg pairwise across all bin pairs (k, l), k ≠ l ----
        inter_pairs = []
        for i, bk in enumerate(actual_bins):
            for bl in actual_bins[i + 1:]:
                D_kl = pairwise_distances(bin_reps[bk], bin_reps[bl], metric=metric)
                inter_pairs.append(D_kl.mean())
        inter_bin = float(np.mean(inter_pairs)) if inter_pairs else 0.0

        result[metric] = {
            "intra_bin":      intra_bin,
            "inter_bin":      inter_bin,
            "separation_gap": inter_bin - intra_bin,
        }

    return result


def _regression_separation_gap_epsilon(
    embeddings: np.ndarray,
    y: np.ndarray,
    epsilon: float | None = None,
    max_samples: int = 300,
) -> dict:
    """
    Epsilon-threshold separation gap (second formulation).

    Two points are "similar"  if |y_i − y_j| ≤ ε,
                  "dissimilar" if |y_i − y_j| > ε.

    ε defaults to the 25th percentile of all pairwise |y_i − y_j| values
    (computed on the subsample), so roughly 25 % of pairs are similar.

    Returns per-metric dicts with keys: d_similar, d_dissimilar, separation_gap_eps.
    """
    y = np.asarray(y, dtype="float32")

    # subsample for O(n²) tractability
    if len(y) > max_samples:
        idx = np.random.choice(len(y), max_samples, replace=False)
        y = y[idx]
        embeddings = embeddings[idx]

    triu_idx = np.triu_indices(len(y), k=1)
    y_diffs = np.abs(y[:, None] - y[None, :])[triu_idx]

    if epsilon is None:
        epsilon = float(np.percentile(y_diffs, 25))

    similar_mask    = y_diffs <= epsilon
    dissimilar_mask = ~similar_mask

    result = {"epsilon": epsilon}
    for metric in ("euclidean", "cosine"):
        X = l2_normalize(embeddings) if metric == "cosine" else embeddings
        D_upper = pairwise_distances(X, metric=metric)[triu_idx]

        d_sim   = float(D_upper[similar_mask].mean())    if similar_mask.any()    else 0.0
        d_disim = float(D_upper[dissimilar_mask].mean()) if dissimilar_mask.any() else 0.0

        result[metric] = {
            "d_similar":        d_sim,
            "d_dissimilar":     d_disim,
            "separation_gap_eps": d_disim - d_sim,
        }

    return result


def _raw_emb_to_numpy(raw_emb, token_slice=None) -> np.ndarray:
    """Convert a raw embedding tensor to 2-D numpy, optionally slicing tokens first."""
    import torch as _torch
    emb = raw_emb.detach().cpu().numpy() if isinstance(raw_emb, _torch.Tensor) else raw_emb
    emb = emb.squeeze()
    if emb.ndim == 3 and token_slice is not None:
        emb = emb[:, token_slice, :].reshape(emb.shape[0], -1)
    else:
        emb = emb.reshape(emb.shape[0], -1) if emb.ndim == 3 else emb
    return emb.astype(np.float32)


def collect_embedding_distances_reg(
    clf,
    config: dict,
    results: dict,
    ctx: EvalContext,
    y_test,
    n_bins: int = 10,
    max_samples_per_bin: int = 100,
    pca: bool = True,
    n_components: float = 0.95,
) -> None:
    """
    Compute regression separation gap per layer for support (train) and query
    (test) sets and attach to ``results[layer_key]["embedding_distances"]``.

    When ``config["separate_y_embeddings"]`` is set, also compute distances
    for feature tokens and label tokens separately.

    A single PCA is fit on a joint sample across all layers before computing
    distances (same approach as :func:`grouped_embedding_distances`).
    """
    y_train_eff = np.asarray(ctx.y_train_effective, dtype="float32")
    y_test_arr  = np.asarray(y_test, dtype="float32")

    all_layer_keys: list[str] = []
    all_embeddings: list      = []

    for param in _layer_params_for_model(config["model"]):
        if param == ENCODER_LAYER_KEY:
            embs = clf.get_feature_encoder_embeddings()
        else:
            embs = clf.get_all_layers_embeddings(**param)
        all_layer_keys += [_layer_key(param, i) for i in range(len(embs))]
        all_embeddings += embs

    def _compute_and_attach(token_slice, result_key):
        arrays = [_raw_emb_to_numpy(raw_emb, token_slice) for raw_emb in all_embeddings]

        pca_model = None
        mu        = 0.0
        if pca:
            X_ref = np.concatenate(arrays, axis=0)
            if len(X_ref) > 5_000:
                X_ref = X_ref[np.random.choice(len(X_ref), 5_000, replace=False)]
            mu        = X_ref.mean(axis=0, keepdims=True)
            pca_model = PCA(n_components=n_components, whiten=True).fit(X_ref - mu)
            print(f"PCA [{result_key}]: retained {pca_model.n_components_} components")

        n = len(y_train_eff)
        for layer_key, emb in zip(all_layer_keys, arrays):
            if layer_key not in results:
                continue
            if pca_model is not None:
                emb = pca_model.transform(emb - mu)
            results[layer_key][result_key] = {
                "support": _regression_separation_gap(emb[:n], y_train_eff, n_bins, max_samples_per_bin),
                "query":   _regression_separation_gap(emb[n:], y_test_arr,  n_bins, max_samples_per_bin),
            }
            results[layer_key][result_key + "_eps"] = {
                "support": _regression_separation_gap_epsilon(emb[:n], y_train_eff),
                "query":   _regression_separation_gap_epsilon(emb[n:], y_test_arr),
            }

    _compute_and_attach(None, "embedding_distances")

    if config.get("separate_y_embeddings"):
        _compute_and_attach(slice(None, -1), "feature_distances")
        _compute_and_attach(-1,              "label_distances")


def collect_layerwise_probing_reg(
    config: dict,
    results: dict,
    layer_store: dict,
    ctx: EvalContext,
    y_test,
) -> None:
    """
    Train a regression probing model on each layer's embeddings and evaluate it
    on every other layer.  Results are stored in ``results["layerwise_probing"]``.

    Probing models: LinearRegression, Ridge, Lasso, RandomForestRegressor.
    """
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.ensemble import RandomForestRegressor

    probing_models = config.get(
        "layerwise_probing_models",
        ["linear_regression", "ridge", "lasso", "random_forest"],
    )

    _probing_registry = {
        "linear_regression": lambda: LinearRegression(),
        "ridge":             lambda: Ridge(alpha=1.0),
        "lasso":             lambda: Lasso(alpha=1.0, max_iter=5000),
        "random_forest":     lambda: RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=0),
    }

    layer_keys  = [k for k in layer_store if LAYER_KEY_PREFIX in k]
    y_train_eff = np.asarray(ctx.y_train_effective, dtype="float32")
    y_test_arr  = np.asarray(y_test, dtype="float32")

    results["layerwise_probing"] = {}

    for model_name in probing_models:
        if model_name not in _probing_registry:
            raise ValueError(
                f"Unknown regression probing model {model_name!r}. "
                f"Expected one of: {sorted(_probing_registry)}"
            )
        results["layerwise_probing"][model_name] = {}

        for train_layer in layer_keys:
            train_emb = embeddings_to_numpy(layer_store[train_layer]["embeddings"])
            probe     = _probing_registry[model_name]()
            probe.fit(train_emb[:len(y_train_eff)], y_train_eff)

            results["layerwise_probing"][model_name][train_layer] = {}
            for eval_layer in layer_keys:
                eval_emb = embeddings_to_numpy(layer_store[eval_layer]["embeddings"])
                entry = {}
                for split_name, X_split, y_true in (
                    ("train", eval_emb[:len(y_train_eff)], y_train_eff),
                    ("test",  eval_emb[len(y_train_eff):], y_test_arr),
                ):
                    y_pred = probe.predict(X_split)
                    entry[split_name] = get_scores("regression", y_true, y_pred)
                sim                        = cosine_similarity(train_emb, eval_emb)
                entry["cosine_similarity"] = float(np.mean(np.abs(np.diag(sim))))
                entry["linear_cka"]        = linear_cka(train_emb, eval_emb)
                results["layerwise_probing"][model_name][train_layer][eval_layer] = entry


def collect_finetuned_decoder_results_reg(
    clf,
    config: dict,
    results: dict,
    ctx: EvalContext,
    y_test,
) -> None:
    """
    Evaluate per-layer predictions from a fine-tuned regression decoder and store
    them under ``results[layer_key]["finetuned_decoder"]``.
    """
    all_preds, _ = clf.get_all_layers_predictions(decoder_type="finetuned")

    for layer_idx, pred in enumerate(all_preds):
        layer_key = f"{LAYER_KEY_PREFIX}{layer_idx}"
        train_pred, test_pred, _, _ = ctx.slice_predictions(pred, pred)

        results[layer_key]["finetuned_decoder"] = {
            "test_scores":  get_scores("regression", y_test, test_pred),
            "train_scores": get_scores("regression", ctx.y_train_effective, train_pred),
        }

# --- Profiler ---

def _build_profiler_context():
    if not ENABLE_PROFILER:
        return nullcontext()
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
        torch.cuda.reset_peak_memory_stats()
    return torch.profiler.profile(
        activities=activities,
        record_shapes=False,
        with_stack=False,
        profile_memory=False,
    )


def _extract_profile_stats(prof) -> dict:
    events = prof.key_averages()
    stats = {
        "cpu_s":   sum(e.cpu_time_total for e in events) / 1_000.0,
        "cpu_mem": sum(e.cpu_memory_usage for e in events) / (1024 ** 2),
    }
    if torch.cuda.is_available():
        stats["gpu_s"]   = sum(e.cuda_time for e in events) / 1_000.0
        stats["gpu_mem"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return stats


# --- Core experiment func ---

def run_single_fold(
    clf,
    config: dict,
    task,
    dataset,
    repeat: int,
    fold: int,
    output_file: str,
    output_extras_dir: str,
    benchmark: str,
) -> None:
    """
    Run one cross-validation fold for a regression task and persist results to disk.
    """
    task_type = resolve_task_type(task)
    assert task_type == "regression", f"Expected regression task, got {task_type}"

    X_train, y_train, X_test, y_test = load_split_data(dataset, task, fold, repeat)

    if config.get("preprocess"):
        pre = Preprocess(task_type)
        X_train, y_train = pre.fit_transform(X_train, y_train)
        X_test,  y_test  = pre.transform(X_test, y_test)

    results = {
        "task_id":    task.id,
        "repeat":     repeat,
        "fold":       fold,
        "task_type":  task_type,
        "n_classes":  1,
        "config":     config,
        "n_train":    len(y_train),
        "n_test":     len(y_test),
        "n_features": X_train.shape[1],
        "y_test":     y_test,
    }
    layer_store = {k: results[k] for k in ("task_id", "repeat", "fold", "config")}

    y_train_part1 = y_train_part2 = None

    with _build_profiler_context() as prof:
        # ---- Fit and predict ----
        if config.get("half_eval"):
            eval_out      = run_holdout_eval_reg(clf, X_train, y_train, X_test, y_test, seed=repeat)
            y_train_part1 = eval_out.pop("_y_train_part1")
            y_train_part2 = eval_out.pop("_y_train_part2")
        elif config.get("full_eval"):
            eval_out = run_transductive_eval_reg(clf, X_train, y_train, X_test, y_test)
        else:
            eval_out = run_standard_eval_reg(clf, X_train, y_train, X_test, y_test)
        results.update(eval_out)

        if hasattr(clf, "get_all_contribution_scores"):
            results["contribution_scores"] = clf.get_all_contribution_scores()

        # ---- Per-layer embeddings & predictions ----
        ctx = collect_layer_results_reg(
            clf, config, results, layer_store,
            y_train, y_test, y_train_part1, y_train_part2,
        )

        if config.get("embedding_distances"):
            collect_embedding_distances_reg(
                clf, config, results, ctx, y_test,
                n_bins=config.get("embedding_distances_n_bins", 10),
            )

        if "finetuned_decoders_path" in config:
            collect_finetuned_decoder_results_reg(clf, config, results, ctx, y_test)

        if config.get("layerwise_probing"):
            collect_layerwise_probing_reg(config, results, layer_store, ctx, y_test)

    if ENABLE_PROFILER and prof is not None:
        results["profile"] = _extract_profile_stats(prof)

    # ---- Persist ----
    with open(output_file, "wb") as f:
        pickle.dump(results, f)

    if output_extras_dir:
        extras_dir = os.path.join(output_extras_dir, benchmark, str(task.id), f"{repeat}_{fold}")
        os.makedirs(extras_dir, exist_ok=True)
        extras_file = os.path.join(extras_dir, config["model_name"] + "_extras.pkl")
        with open(extras_file, "wb") as f:
            pickle.dump(layer_store, f)


def run_experiment(
    benchmark: str,
    task_id: str,
    config_path: str,
    output_root_dir: str,
    output_extras_dir: str,
    lite_evaluation: bool,
    rerun: bool,
) -> None:
    """
    Run regression experiments for one or all tasks in a benchmark.

    Parameters
    ----------
    task_id : str
        A numeric OpenML task ID, or ``"all"`` to run every task in the benchmark.
    config_path : str
        Dotted path to the config module, e.g. ``"tabpfn_v2.config_c0"``.
        The ``"configs."`` prefix is prepended automatically.
    rerun : bool
        If ``False``, skip any fold whose output file already exists.
    """
    config_path = "configs_reg." + config_path
    task_ids    = BENCHMARK_TASK_IDS[benchmark] if task_id == "all" else [int(task_id)]
    configs, reg_classes = get_regressor_config_list(config_path)

    for tid in task_ids:
        task      = openml.tasks.get_task(tid)
        dataset   = task.get_dataset()
        n_repeats, n_folds = determine_repeats_and_folds(task, dataset, lite_evaluation)

        print(
            f"\nTask {task.id} | Dataset {dataset.id} ({dataset.name}) | "
            f"Config {config_path} | {n_repeats} repeat(s) × {n_folds} fold(s)"
        )

        for repeat in range(n_repeats):
            set_seeds(repeat)
            for fold in range(n_folds):
                fold_dir = os.path.join(output_root_dir, benchmark, str(tid), f"{repeat}_{fold}")
                os.makedirs(fold_dir, exist_ok=True)

                for config, reg_class in zip(configs, reg_classes):
                    output_file = os.path.join(fold_dir, config["model_name"] + ".pkl")
                    if os.path.exists(output_file) and not rerun:
                        print(f"  Skipping {config['model_name']} (output exists)")
                        continue

                    print(f"  repeat {repeat} | fold {fold} | {config['model_name']}")
                    clf = reg_class(**config["model_parameters"], random_state=repeat)
                    run_single_fold(
                        clf, config, task, dataset,
                        repeat, fold,
                        output_file, output_extras_dir, benchmark,
                    )


# --- CLI ---

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run tabular ML regression probing experiments on OpenML benchmarks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--benchmark",         type=str,  default="TabArena_reg",
                        choices=list(BENCHMARK_TASK_IDS),
                        help="Which benchmark suite to use.")
    parser.add_argument("--task_id",           type=str,  default="all",
                        help="OpenML task ID, or 'all' to run the full benchmark.")
    parser.add_argument("--config",            type=str,  default="tabpfn_v2.config_c0",
                        help="Config module path (e.g. 'tabpfn_v2.config_c0').")
    parser.add_argument("--output_root_dir",   type=str,  default="./results_reg",
                        help="Root directory for main result pickles.")
    parser.add_argument("--output_extras_dir", type=str,  default="",
                        help="Directory for per-layer embedding pickles. Empty = disabled.")
    parser.add_argument("--lite_evaluation",   action="store_true",
                        help="Use a single fold/repeat (fast debugging mode).")
    parser.add_argument("--rerun",             action="store_true",
                        help="Re-run even if the output file already exists.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if len(args.config.split(".")) == 1:
        # No model prefix given — run every default regression model with this config
        for model in DEFAULT_MODELS:
            run_experiment(
                args.benchmark, args.task_id, f"{model}.{args.config}",
                args.output_root_dir, args.output_extras_dir,
                args.lite_evaluation, args.rerun,
            )
    else:
        run_experiment(
            args.benchmark, args.task_id, args.config,
            args.output_root_dir, args.output_extras_dir,
            args.lite_evaluation, args.rerun,
        )


if __name__ == "__main__":
    main()
