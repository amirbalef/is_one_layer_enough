from __future__ import annotations

import copy
import warnings
from pathlib import Path
from packaging import version
from typing import Optional, List, Dict

import numpy as np
import torch
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from limix.inference.predictor import LimiXPredictor

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
OLD_SKLEARN = version.parse(sklearn.__version__) < version.parse("1.6")


class LimiXRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        random_state: int | None = 0,
        inference_config: Optional[str | Path] = None,
        layers_info: Optional[Dict[str, List[tuple]]] = None,
        task_type: str = "Regression",
        finetuned_decoders_path: str | None = None,
    ):
        self.device = device
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.device)

        self.random_state = random_state
        self.layers_info = layers_info
        self.inference_config = (
            inference_config
            if inference_config is not None
            else str(Path(__file__).resolve().parent.parent / "config" / "reg_default_noretrieval.json")
        )
        self.model_path = (
            model_path
            if model_path is not None
            else str(Path(__file__).resolve().parent.parent.parent.parent) + "/weights/Limix/LimiX-16M.ckpt"
        )
        self.task_type = task_type
        self.predictor = None
        self.finetuned_decoders_path = finetuned_decoders_path
        if self.finetuned_decoders_path is not None:
            self.load_finetuned_decoders()

    def _more_tags(self):
        return dict(non_deterministic=True)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.non_deterministic = True
        return tags

    @torch.no_grad()
    def fit(self, X, y):
        if OLD_SKLEARN:
            X, y = self._validate_data(X, y, dtype=None, cast_to_ndarray=False)
        else:
            X, y = self._validate_data(X, y, dtype=None, skip_check_array=True)

        self.predictor = LimiXPredictor(
            device=self.device,
            model_path=self.model_path,
            inference_config=self.inference_config,
            seed=self.random_state,
            layers_info=self.layers_info,
        )

        self.X = X

        # Normalize labels so the network sees values in a stable range
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        self.y_scaler_ = StandardScaler()
        self.y = self.y_scaler_.fit_transform(y).ravel()

        return self

    @torch.no_grad()
    def predict(self, X):
        check_is_fitted(self)
        if isinstance(X, np.ndarray) and len(X.shape) == 1:
            raise ValueError("The provided input X is one-dimensional. Reshape your data.")

        if OLD_SKLEARN:
            X = self._validate_data(X, reset=False, dtype=None, cast_to_ndarray=False)
        else:
            X = self._validate_data(X, reset=False, dtype=None, skip_check_array=True)

        output = self.predictor.predict(self.X, self.y, X, task_type=self.task_type)

        if isinstance(output, torch.Tensor):
            preds = output.float().cpu().numpy()
        else:
            preds = np.asarray(output)

        return self.y_scaler_.inverse_transform(preds.reshape(-1, 1)).ravel()

    def model_init(self):
        if self.predictor is None:
            self.predictor = LimiXPredictor(
                device=self.device,
                model_path=self.model_path,
                inference_config=self.inference_config,
                seed=self.random_state,
                layers_info=self.layers_info,
            )
            self.predictor.model.to(device=self.device)

    def get_decoder(self):
        self.model_init()
        return self.predictor.model.reg_y_decoder

    def get_decoder_pre_norm(self):
        return self.predictor.model.encoder_out_norm

    def get_feature_encoder_embeddings(self):
        return [self.predictor.model.transformer_encoder.layers[self.layers_info[0][0]].in_embeddings]

    def get_feature_encoder_predictions(self):
        return self.get_all_layers_predictions(embeddings=self.get_feature_encoder_embeddings())

    def get_all_layers_embeddings(self):
        embeddings = []
        for l, info in self.layers_info:
            layer = self.predictor.model.transformer_encoder.layers[l]
            embeddings.append(layer.out_embeddings)
        return embeddings

    @torch.no_grad()
    def get_all_layers_predictions(self, embeddings=None, train_size: int | None = None, decoder_type: str = "default"):
        if embeddings is None:
            embeddings = self.get_all_layers_embeddings()

        device = next(self.predictor.model.parameters()).device
        all_layer_predictions = []

        for l, emb in enumerate(embeddings):
            emb = self.predictor.model.encoder_out_norm(emb.to(device).float())

            if decoder_type == "default":
                decoder = self.get_decoder()
            elif decoder_type == "finetuned":
                decoder = self.finetuned_decoders[l].to(device)
            else:
                raise ValueError(f"Unknown decoder_type {decoder_type!r}")

            # Select y-token (last token in feature dimension): (batch, seq_len, n_tokens, hidden) → (batch, seq_len, hidden)
            if emb.dim() == 4:
                emb = emb[:, :, -1, :]

            # Select test tokens if train_size is provided
            if train_size is not None:
                emb = emb[:, train_size:]

            preds = decoder(emb).squeeze()  # (seq_len,) for batch=1
            preds_np = preds.float().cpu().numpy()
            preds_np = self.y_scaler_.inverse_transform(preds_np.reshape(-1, 1)).ravel()
            all_layer_predictions.append(preds_np)

        return all_layer_predictions, None

    def model_inference(self, X, y, support_size):
        y_full = torch.cat(
            [y, torch.zeros((X.shape[0], X.shape[1] - support_size), device=y.device, dtype=y.dtype)],
            dim=1,
        ).to(self.device)
        X_full = X.to(self.device)
        output = self.predictor.model(
            X_full, y_full, eval_pos=int(support_size), task_type="reg", layers_info=self.layers_info
        )
        return output

    def load_finetuned_decoders(self):
        self.model_init()
        self.finetuned_decoders = []
        for l, info in self.layers_info:
            decoder = copy.deepcopy(self.get_decoder())
            state_dict = torch.load(
                self.finetuned_decoders_path + f"/decoder_layer_{l}.pth",
                map_location=torch.device("cpu"),
            )
            decoder.load_state_dict(state_dict)
            self.finetuned_decoders.append(decoder)
        return self.finetuned_decoders
