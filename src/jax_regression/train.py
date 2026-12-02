from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .model import mlp_apply


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 300
    batch_size: int = 32
    learning_rate: float = 0.01
    momentum: float = 0.90
    l2_penalty: float = 1e-4
    patience: int = 30
    gradient_clip: float | None = None
    warmup_epochs: int = 0
    final_learning_rate_ratio: float = 1.0
    loss: str = "mse"
    huber_delta: float = 1.0


@dataclass(frozen=True)
class TrainingResult:
    parameters: tuple[dict[str, jax.Array], ...]
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_loss: float


def _validate_training_arrays(
    features: np.ndarray,
    targets: np.ndarray,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float32)
    labels = np.asarray(targets, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"{name} features must be two-dimensional")
    if labels.ndim != 1:
        raise ValueError(f"{name} targets must be one-dimensional")
    if values.shape[0] != labels.shape[0]:
        raise ValueError(f"{name} features and targets must have the same rows")
    if values.shape[0] == 0:
        raise ValueError(f"{name} data must not be empty")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(labels)):
        raise ValueError(f"{name} data must contain only finite values")
    return values, labels


def regression_loss(
    parameters,
    features,
    targets,
    l2_penalty: float = 0.0,
    loss: str = "mse",
    huber_delta: float = 1.0,
):
    predictions = mlp_apply(parameters, features)
    residuals = predictions - targets
    weight_penalty = sum(jnp.sum(layer["weights"] ** 2) for layer in parameters)
    if loss == "mse":
        data_loss = jnp.mean(residuals**2)
    elif loss == "huber":
        abs_residuals = jnp.abs(residuals)
        quadratic = jnp.minimum(abs_residuals, huber_delta)
        linear = abs_residuals - quadratic
        data_loss = jnp.mean(0.5 * quadratic**2 + huber_delta * linear)
    elif loss == "pseudo_huber":
        scaled = residuals / huber_delta
        data_loss = jnp.mean(huber_delta**2 * (jnp.sqrt(1.0 + scaled**2) - 1.0))
    else:
        raise ValueError("loss must be 'mse', 'huber', or 'pseudo_huber'")
    return data_loss + l2_penalty * weight_penalty


def mse_loss(parameters, features, targets, l2_penalty: float = 0.0):
    return regression_loss(parameters, features, targets, l2_penalty=l2_penalty)


def tree_l2_norm(values) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(values)
    if not leaves:
        return jnp.array(0.0, dtype=jnp.float32)
    squared_norm = sum((jnp.sum(leaf**2) for leaf in leaves), jnp.array(0.0))
    return jnp.sqrt(squared_norm)


def clip_gradients(gradients, max_norm: float):
    norm = tree_l2_norm(gradients)
    safe_scale = jnp.minimum(1.0, max_norm / (norm + 1e-8))
    scale = jnp.where(max_norm > 0, safe_scale, 1.0)
    clipped = jax.tree_util.tree_map(lambda gradient: gradient * scale, gradients)
    return clipped, norm


def learning_rate_for_epoch(epoch: int, config: TrainingConfig) -> float:
    if epoch < 1:
        raise ValueError("epoch is one-indexed and must be positive")
    if config.warmup_epochs > 0 and epoch <= config.warmup_epochs:
        return config.learning_rate * epoch / config.warmup_epochs

    decay_epochs = max(1, config.epochs - config.warmup_epochs)
    progress = (epoch - config.warmup_epochs - 1) / max(1, decay_epochs - 1)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    ratio = config.final_learning_rate_ratio + (1.0 - config.final_learning_rate_ratio) * cosine
    return float(config.learning_rate * ratio)


@partial(jax.jit, static_argnames=("loss",))
def gradient_step(
    parameters,
    velocity,
    features,
    targets,
    learning_rate: float,
    momentum: float,
    l2_penalty: float,
    gradient_clip: float,
    loss: str,
    huber_delta: float,
):
    loss_value, gradients = jax.value_and_grad(regression_loss)(
        parameters,
        features,
        targets,
        l2_penalty,
        loss,
        huber_delta,
    )
    gradients, gradient_norm = clip_gradients(gradients, gradient_clip)
    velocity = jax.tree_util.tree_map(
        lambda previous, gradient: momentum * previous + gradient,
        velocity,
        gradients,
    )
    parameters = jax.tree_util.tree_map(
        lambda parameter, update: parameter - learning_rate * update,
        parameters,
        velocity,
    )
    return parameters, velocity, loss_value, gradient_norm


def train_model(
    parameters,
    features: np.ndarray,
    targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
    config: TrainingConfig,
    key: jax.Array,
) -> TrainingResult:
    features, targets = _validate_training_arrays(features, targets, "training")
    validation_features, validation_targets = _validate_training_arrays(
        validation_features,
        validation_targets,
        "validation",
    )
    if not parameters:
        raise ValueError("parameters must contain at least one layer")
    input_dim = int(parameters[0]["weights"].shape[0])
    if features.shape[1] != input_dim or validation_features.shape[1] != input_dim:
        raise ValueError("feature columns must match the first layer input size")
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("epochs and batch_size must be at least 1")
    if not np.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("learning_rate must be greater than 0")
    if not np.isfinite(config.momentum) or not 0 <= config.momentum < 1:
        raise ValueError("momentum must be between 0 and 1")
    if not np.isfinite(config.l2_penalty) or config.l2_penalty < 0 or config.patience < 1:
        raise ValueError("l2_penalty must not be negative and patience must be positive")
    if config.gradient_clip is not None and (not np.isfinite(config.gradient_clip) or config.gradient_clip <= 0):
        raise ValueError("gradient_clip must be positive when provided")
    if config.warmup_epochs < 0 or config.warmup_epochs >= config.epochs:
        raise ValueError("warmup_epochs must be non-negative and smaller than epochs")
    if not np.isfinite(config.final_learning_rate_ratio) or not 0.0 < config.final_learning_rate_ratio <= 1.0:
        raise ValueError("final_learning_rate_ratio must be in (0, 1]")
    if config.loss not in {"mse", "huber", "pseudo_huber"}:
        raise ValueError("loss must be 'mse', 'huber', or 'pseudo_huber'")
    if not np.isfinite(config.huber_delta) or config.huber_delta <= 0:
        raise ValueError("huber_delta must be greater than 0")

    velocity = jax.tree_util.tree_map(jnp.zeros_like, parameters)
    best_parameters = parameters
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        epoch_learning_rate = learning_rate_for_epoch(epoch, config)
        key, permutation_key = jax.random.split(key)
        permutation = np.asarray(
            jax.random.permutation(permutation_key, len(features))
        )
        epoch_gradient_norms: list[float] = []
        for start in range(0, len(features), config.batch_size):
            indices = permutation[start : start + config.batch_size]
            parameters, velocity, _, gradient_norm = gradient_step(
                parameters,
                velocity,
                features[indices],
                targets[indices],
                epoch_learning_rate,
                config.momentum,
                config.l2_penalty,
                config.gradient_clip or 0.0,
                config.loss,
                config.huber_delta,
            )
            epoch_gradient_norms.append(float(gradient_norm))

        train_loss = float(
            regression_loss(
                parameters,
                features,
                targets,
                l2_penalty=config.l2_penalty,
                loss=config.loss,
                huber_delta=config.huber_delta,
            )
        )
        validation_loss = float(
            regression_loss(
                parameters,
                validation_features,
                validation_targets,
                l2_penalty=config.l2_penalty,
                loss=config.loss,
                huber_delta=config.huber_delta,
            )
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "gradient_norm": float(np.mean(epoch_gradient_norms)),
                "learning_rate": epoch_learning_rate,
            }
        )

        if validation_loss < best_validation_loss - 1e-6:
            best_parameters = parameters
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            break

    return TrainingResult(
        parameters=best_parameters,
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_validation_loss,
    )
