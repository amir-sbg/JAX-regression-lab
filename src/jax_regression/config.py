from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    validation_size: float = 0.20
    test_size: float = 0.20
    hidden_dims: tuple[int, ...] = (64, 32)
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
    ridge_alpha: float = 1.0
    ridge_alpha_grid: tuple[float, ...] = ()
    permutation_repeats: int = 5
    curvature_probes: int = 4
    output_dir: Path = Path("artifacts")
    report_dir: Path = Path("reports")

    def __post_init__(self) -> None:
        if not self.hidden_dims or any(width < 1 for width in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive widths")
        if not isfinite(self.validation_size) or not isfinite(self.test_size) or not 0 < self.validation_size < 1 or not 0 < self.test_size < 1:
            raise ValueError("validation_size and test_size must be between 0 and 1")
        if self.validation_size + self.test_size >= 1:
            raise ValueError("validation_size and test_size must sum to less than 1")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be at least 1")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0")
        if not isfinite(self.momentum) or not 0 <= self.momentum < 1:
            raise ValueError("momentum must be between 0 and 1")
        if not isfinite(self.l2_penalty) or not isfinite(self.ridge_alpha) or self.l2_penalty < 0 or self.ridge_alpha < 0:
            raise ValueError("regularization values must not be negative")
        if any(not isfinite(alpha) or alpha < 0 for alpha in self.ridge_alpha_grid):
            raise ValueError("ridge_alpha_grid values must be finite and non-negative")
        if self.patience < 1:
            raise ValueError("patience must be at least 1")
        if self.gradient_clip is not None and (not isfinite(self.gradient_clip) or self.gradient_clip <= 0):
            raise ValueError("gradient_clip must be positive when provided")
        if self.warmup_epochs < 0 or self.warmup_epochs >= self.epochs:
            raise ValueError("warmup_epochs must be non-negative and smaller than epochs")
        if not isfinite(self.final_learning_rate_ratio) or not 0.0 < self.final_learning_rate_ratio <= 1.0:
            raise ValueError("final_learning_rate_ratio must be in (0, 1]")
        if self.loss not in {"mse", "huber", "pseudo_huber"}:
            raise ValueError("loss must be 'mse', 'huber', or 'pseudo_huber'")
        if not isfinite(self.huber_delta) or self.huber_delta <= 0:
            raise ValueError("huber_delta must be greater than 0")
        if self.permutation_repeats < 1:
            raise ValueError("permutation_repeats must be at least 1")
        if self.curvature_probes < 1:
            raise ValueError("curvature_probes must be at least 1")


def prepare_output_directories(config: ExperimentConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.report_dir.mkdir(parents=True, exist_ok=True)
