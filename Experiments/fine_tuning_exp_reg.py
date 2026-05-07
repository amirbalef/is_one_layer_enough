"""
fine_tuning_exp_reg.py
----------------------
Fine-tune per-layer decoders on synthetic prior data for **regression**.

Each transformer layer gets its own decoder head, trained independently
with AdamW. Loss objective:
  - TabPFN family (tabpfn_v2, tabpfn_v2_5, nanotabpfn, tabpfn_mix):
      bar distribution / cross-entropy over discretised bins, matching the
      native TabPFN training objective.  Targets are z-score normalised
      per batch before computing the loss.
  - Other models (LimiX, …): MSE loss (no normalisation).

Training progress is logged to Weights & Biases.

Typical usage
-------------
python fine_tuning_exp_reg.py --config tabpfn_v2.config_finetuning_decoder_reg
"""

import argparse
import copy
import math
import os
import pickle
import warnings

import h5py
import numpy as np
import torch
import torch.nn as nn
import wandb
from sklearn.preprocessing import StandardScaler
from importlib import import_module
from tqdm import tqdm
from torch.utils.data import DataLoader, IterableDataset
from tabicl.prior.genload import LoadPriorDataset

warnings.warn = lambda *a, **kw: None
warnings.filterwarnings("ignore")


# ------ Criterion helpers ------

def _get_bar_distribution(clf) -> nn.Module | None:
    """Return the bar distribution from *clf*, or ``None`` if unavailable."""
    if hasattr(clf, "bardist_"):                                   # tabpfn_v2
        return clf.bardist_
    if hasattr(clf, "znorm_space_bardist_"):                       # tabpfn_v2_5
        return clf.znorm_space_bardist_
    if hasattr(clf, "dist") and hasattr(clf.dist, "borders"):      # nanotabpfn
        return clf.dist
    return None


def get_criterion(clf) -> tuple[nn.Module, bool]:
    """Return ``(criterion, use_bar_dist)`` for *clf*.

    TabPFN family models expose a ``FullSupportBarDistribution``; we use
    that as the criterion (cross-entropy over bins).  For other models we
    fall back to MSELoss.
    """
    bar_dist = _get_bar_distribution(clf)
    if bar_dist is not None:
        return bar_dist, True
    return nn.MSELoss(), False


# ------ Regressor registry ------

_REGRESSOR_REGISTRY: dict[str, tuple[str, str]] = {
    "tabpfn_v2":           ("tabpfn_v2",   "TabPFNRegressor"),
    "real_tabpfn_v2":      ("tabpfn_v2",   "TabPFNRegressor"),
    "tabpfn_v2_5":         ("tabpfn_v2_5", "TabPFNRegressor"),
    "real_tabpfn_v2_5":    ("tabpfn_v2_5", "TabPFNRegressor"),
    "tabpfn_mix":          ("tabpfn_mix",  "TabPFNMixRegressor"),
    "tabforestpfn":        ("tabpfn_mix",  "TabPFNMixRegressor"),
    "tabforest":           ("tabpfn_mix",  "TabPFNMixRegressor"),
    "mitra":               ("mitra",       "MitraRegressor"),
    "nanotabpfn":          ("nanotabpfn",  "NanoTabPFNRegressor"),
    "limix_2m":            ("limix",       "LimiXRegressor"),
    "limix_16m":           ("limix",       "LimiXRegressor"),
}


def _resolve_regressor_class(model_name: str):
    """Return the regressor class for *model_name*."""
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
    """
    Load the config list from *config_path* and resolve each config's regressor class.

    Returns
    -------
    configs : list of dict
    regressor_classes : list of type
    """
    configs = import_module(config_path).generate_config_list()
    regressor_classes = [_resolve_regressor_class(cfg["model"]) for cfg in configs]
    return configs, regressor_classes


# ------CLI ------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune per-layer decoders on prior data (regression).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="tabpfn_v2.config_finetuning_decoder",
        help="Dotted config module path (e.g. 'tabpfn_v2.config_finetuning_decoder').",
    )
    return parser.parse_args()


# ---------- Loading priors (synthetic datasets) -------------------

class H5PriorDataset(IterableDataset):
    """IterableDataset that streams batches from a pre-generated HDF5 prior file.

    Expected HDF5 keys: ``X`` (N, seq_len, n_feat), ``y`` (N, seq_len),
    ``num_features`` (N,), ``single_eval_pos`` (N,).
    """

    def __init__(self, h5_path: str, batch_size: int):
        self.h5_path = h5_path
        self.batch_size = batch_size

    def __iter__(self):
        with h5py.File(self.h5_path, "r") as f:
            n       = f["X"].shape[0]
            seq_len = f["X"].shape[1]
            idx = 0
            while True:
                end = idx + self.batch_size
                if end > n:
                    idx = 0
                    end = self.batch_size
                X           = torch.from_numpy(f["X"][idx:end])
                y           = torch.from_numpy(f["y"][idx:end])
                d           = torch.from_numpy(f["num_features"][idx:end])
                train_sizes = torch.from_numpy(f["single_eval_pos"][idx:end])
                seq_lens    = torch.full((end - idx,), seq_len, dtype=torch.int32)
                yield X, y, d, seq_lens, train_sizes
                idx = end


def build_dataloader(config: dict, device: str) -> DataLoader:
    """
    Construct a DataLoader backed by either an ``H5PriorDataset`` (when
    ``prior_h5_path`` is set in *config*) or a ``LoadPriorDataset``.

    The dataset handles its own internal batching, so ``batch_size=None``
    is passed to the DataLoader to avoid double-batching.
    """
    if "prior_h5_path" in config:
        dataset = H5PriorDataset(config["prior_h5_path"], config["prior_batch_size"])
        return DataLoader(dataset, batch_size=None, shuffle=False, num_workers=0)

    dataset = LoadPriorDataset(
        data_dir=config["prior_data_dir"],
        batch_size=config["prior_batch_size"],
        ddp_world_size=1,
        ddp_rank=0,
        start_from=0,
        delete_after_load=False,
        device="cpu",
    )
    return DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=1,
        prefetch_factor=4,
        pin_memory=False,
        pin_memory_device=device,
    )


# ------------- Loading Model Utils -------------------

def resolve_number_of_layers(config: dict) -> int:
    """Infer the number of transformer layers from the model config."""
    if config["model_name"] == "tabicl":
        return len(config["model_parameters"]["predictor_layers_info"])
    return len(config["model_parameters"]["layers_info"])


def build_decoders_and_optimizers(
    model_decoder: nn.Module, n_layers: int
) -> tuple[list[nn.Module], list[torch.optim.Optimizer]]:
    """
    Create one independent decoder + AdamW optimizer per layer (plus the final layer).

    Returns
    -------
    decoders : list of nn.Module, length ``n_layers``
    optimizers : list of Optimizer, same length
    """
    decoders:    list[nn.Module]                = []
    optimizers:  list[torch.optim.Optimizer]    = []

    for _ in range(n_layers):
        decoder   = copy.deepcopy(model_decoder)
        optimizer = torch.optim.AdamW(
            decoder.parameters(), lr=3e-5, weight_decay=1e-4
        )
        decoders.append(decoder)
        optimizers.append(optimizer)

    return decoders, optimizers


# ---------- Training step ---------------

def train_step(
    embeddings:      torch.Tensor,
    targets:         torch.Tensor,
    decoder:         nn.Module,
    optimizer:       torch.optim.Optimizer,
    criterion:       nn.Module,
    train_size:      int,
    needs_transpose: bool,
    use_bar_dist:    bool = False,
) -> float:
    """
    Run one gradient update for a single decoder on a single batch (regression).

    Parameters
    ----------
    embeddings : Tensor of shape ``(batch, seq, hidden)``
        Full-sequence embeddings; the test portion starts at index *train_size*.
    targets : Tensor of shape ``(batch, n_test)``
        Ground-truth values for the test rows.
        For bar-distribution models these should already be z-score normalised
        (per-dataset) by the caller.
    needs_transpose : bool
        Some decoder architectures expect ``(seq, batch, hidden)`` input.
    use_bar_dist : bool
        If ``True``, *criterion* is a ``FullSupportBarDistribution`` and
        ``preds`` shape is ``(batch, n_test, num_bars)``.
        If ``False``, *criterion* is MSELoss and we squeeze the last dim.

    Returns
    -------
    float
        The scalar loss value for this step (``nan`` if the update was skipped).
    """
    decoder.train()

    test_emb = embeddings[:, train_size:]
    preds    = decoder(test_emb.transpose(0, 1)).transpose(0, 1) if needs_transpose \
               else decoder(test_emb)

    if use_bar_dist:
        # preds: (batch, n_test, num_bars) — bar distribution returns per-sample NLL
        dev = criterion.borders.device
        loss = criterion(preds.to(dev), targets.float().to(dev)).mean()
    else:
        # preds: (batch, n_test, 1) or (batch, n_test) → squeeze to (batch, n_test)
        loss = criterion(preds.squeeze(-1), targets.float())

    if not torch.isfinite(loss):
        print("Skipping batch: non-finite loss")
        return float("nan")

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
    optimizer.step()

    return loss.item()


def _prepare_embeddings(clf, config: dict) -> list[torch.Tensor]:
    """
    Retrieve layer embeddings from *clf* and apply optional pre-norm and
    label-token selection.
    """
    embeddings = clf.get_all_layers_embeddings()

    if config.get("decoder_pre_norm", False):
        pre_norm = clf.get_decoder_pre_norm()
        target_device = next(clf.get_decoder().parameters()).device
        embeddings = [
            pre_norm(emb.to(target_device).float()).detach()
            for emb in embeddings
        ]

    if config.get("separate_y_embeddings", False):
        # Keep only the label token (last token in the sequence dimension)
        embeddings = [emb[:, :, -1, :] for emb in embeddings]

    return embeddings


def _log_losses(step: int, avg_loss: list, micro_batch_size: int, training_batch_size: int) -> None:
    """Log per-layer losses to W&B, handling both gradient-accumulation modes."""
    steps = training_batch_size // micro_batch_size

    if steps == 0:
        # Each entry in avg_loss is itself a list (one value per sub-batch)
        n_sub = micro_batch_size // training_batch_size
        for sub_idx in range(n_sub):
            log_res = {"epoch": step * n_sub + sub_idx}
            for layer_idx, layer_losses in enumerate(avg_loss):
                log_res[f"loss_layer_{layer_idx}"] = layer_losses[sub_idx]
            wandb.log(log_res)
    else:
        log_res = {"epoch": step}
        for layer_idx, loss in enumerate(avg_loss):
            log_res[f"loss_layer_{layer_idx}"] = loss
        wandb.log(log_res)
    print(log_res)


def run_on_micro_batches(
    step:          int,
    clf,
    n_layers:      int,
    batch:         list,
    decoders:      list[nn.Module],
    optimizers:    list[torch.optim.Optimizer],
    criterion:     nn.Module,
    config:        dict,
    device:        str,
    use_bar_dist:  bool = False,
) -> list:
    """
    Process one macro-batch as a sequence of micro-batches, accumulate
    embeddings, then run one decoder update per layer.

    Returns
    -------
    list
        Accumulated loss values for this step (appended to the caller's
        ``loss_per_step`` log).
    """
    prior_batch_size    = config["prior_batch_size"]
    micro_batch_size    = config["micro_batch_size"]
    training_batch_size = config["training_batch_size"]
    needs_transpose     = config.get("needs_transpose", False)

    # Materialise any nested tensors
    batch = [t.to_padded_tensor(padding=0.0) if t.is_nested else t for t in batch]

    n_micro_batches = math.ceil(prior_batch_size / micro_batch_size)
    # Transpose: list-of-tensors → list-of-micro-batch tuples
    micro_batches = list(zip(*[torch.split(t, micro_batch_size, dim=0) for t in batch]))

    gradient_acc_steps = training_batch_size // micro_batch_size

    accumulated_embeddings: list[torch.Tensor] = []
    accumulated_targets:    list[torch.Tensor] = []
    step_avg_losses: list = []

    for idx, micro_batch in enumerate(tqdm(micro_batches, desc=f"Step {step}")):
        X, y, _d, seq_len, train_size = micro_batch
        train_size = int(train_size[0])
        y_train    = y[:, :train_size]
        y_test     = y[:, train_size:]

        if use_bar_dist:
            # Z-score normalise targets per dataset (row) using training-split stats
            y_mean  = y_train.float().mean(dim=1, keepdim=True)          # (B, 1)
            y_std   = y_train.float().std(dim=1, keepdim=True).clamp(min=1e-8)
            y_test  = (y_test.float() - y_mean) / y_std
        else:
            # Fit a StandardScaler per dataset (row) on the training split
            y_train_np = y_train.float().numpy()
            y_test_np  = y_test.float().numpy()
            y_test_scaled = np.zeros_like(y_test_np)
            for i in range(y_train_np.shape[0]):
                scaler = StandardScaler()
                scaler.fit(y_train_np[i].reshape(-1, 1))
                y_test_scaled[i] = scaler.transform(y_test_np[i].reshape(-1, 1)).flatten()
            y_test = torch.from_numpy(y_test_scaled)

        with torch.no_grad():
            clf.model_inference(X, y_train, train_size)
                
        embeddings = _prepare_embeddings(clf, config)
        embeddings = torch.stack(embeddings, dim=0)  # (n_layers, batch, seq, hidden)

        accumulated_embeddings.append(embeddings.clone())
        accumulated_targets.append(y_test.clone())

        # Fire a decoder update when the accumulation window is full
        update_now = (gradient_acc_steps == 0) or (idx % gradient_acc_steps == gradient_acc_steps - 1)
        if not update_now:
            continue

        stacked_emb     = torch.cat(accumulated_embeddings, dim=1)   # (n_layers, total_batch, ...)
        stacked_targets = torch.cat(accumulated_targets, dim=0)

        avg_loss: list = []
        for layer_emb, decoder, optimizer in zip(stacked_emb, decoders, optimizers):
            layer_emb       = layer_emb.to(device)
            decoder         = decoder.to(device)
            stacked_targets = stacked_targets.to(device)

            if gradient_acc_steps == 0:
                # Sub-batch loop when training_batch_size < micro_batch_size
                sub_losses = [
                    train_step(
                        layer_emb[b : b + training_batch_size],
                        stacked_targets[b : b + training_batch_size],
                        decoder, optimizer, criterion, train_size, needs_transpose,
                        use_bar_dist=use_bar_dist,
                    )
                    for b in range(0, micro_batch_size, training_batch_size)
                ]
                avg_loss.append(sub_losses)
            else:
                loss = train_step(
                    layer_emb, stacked_targets,
                    decoder, optimizer, criterion, train_size, needs_transpose,
                    use_bar_dist=use_bar_dist,
                )
                avg_loss.append(loss)

        _log_losses(step, avg_loss, micro_batch_size, training_batch_size)
        step_avg_losses.append(avg_loss)

        accumulated_embeddings = []
        accumulated_targets    = []

    return step_avg_losses


# ------------- Checkpointing  --------------------------

def save_checkpoint(
    config:         dict,
    decoders:       list[nn.Module],
    loss_per_step:  dict,
    step:           int,
) -> None:
    """
    Save decoder weights and the loss log every ``config["save_every_step"]`` steps.
    """
    if (step + 1) % config["save_every_step"] != 0:
        return

    save_dir = config["saving_dir"]
    os.makedirs(save_dir, exist_ok=True)

    for layer_idx, decoder in enumerate(decoders):
        torch.save(decoder.state_dict(), os.path.join(save_dir, f"decoder_layer_{layer_idx}.pth"))

    with open(os.path.join(save_dir, "loss_per_step.pkl"), "wb") as f:
        pickle.dump(loss_per_step, f)

    print(f"  Checkpoint saved to {save_dir} (step {step + 1})")


# ------------- Main ----------------------------------

def main() -> None:
    args = _parse_args()

    # ---- Config ----
    config_path          = "configs_reg." + args.config
    configs, reg_classes = get_regressor_config_list(config_path)
    config               = configs[0]
    reg_class            = reg_classes[0]

    # ---- W&B ----
    wandb.init(
        project="TFM-decoder-finetuning-regression",
        name=config["model"],
        config=config,
        mode=config["wandb_mode"],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Data ----
    dataloader = iter(build_dataloader(config, device))

    # ---- Model ----
    clf           = reg_class(**config["model_parameters"], random_state=0)
    n_layers      = resolve_number_of_layers(config)
    decoders, optimizers = build_decoders_and_optimizers(clf.get_decoder(), n_layers)
    decoders = [d.to(device) for d in decoders]

    # ---- Criterion: bar distribution for TabPFN family, MSE otherwise ----
    criterion, use_bar_dist = get_criterion(clf)
    criterion_name = type(criterion).__name__

    print(
        f"Model: {config['model']} | Layers: {n_layers} decoders | "
        f"Device: {device} | Steps: {config['training_max_steps']} | "
        f"Criterion: {criterion_name} (bar_dist={use_bar_dist})"
    )

    # ---- Training loop ----
    loss_per_step: dict = {}

    for step in range(config["training_max_steps"]):
        batch       = next(dataloader)
        step_losses = run_on_micro_batches(
            step, clf, n_layers, batch, decoders, optimizers, criterion, config, device,
            use_bar_dist=use_bar_dist,
        )
        loss_per_step[step] = step_losses
        save_checkpoint(config, decoders, loss_per_step, step)


if __name__ == "__main__":
    main()
