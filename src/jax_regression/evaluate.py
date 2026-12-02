from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _matching_arrays(targets, predictions) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(targets, dtype=np.float64)
    estimated = np.asarray(predictions, dtype=np.float64)
    if actual.shape != estimated.shape:
        raise ValueError("targets and predictions must have the same shape")
    if actual.size == 0:
        raise ValueError("targets and predictions must not be empty")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(estimated)):
        raise ValueError("targets and predictions must contain only finite values")
    return actual, estimated


def regression_metrics(targets, predictions) -> dict[str, float]:
    actual, estimated = _matching_arrays(targets, predictions)
    residuals = estimated - actual
    absolute_errors = np.abs(residuals)
    mse = float(np.mean(residuals**2))
    total_variation = np.sum((actual - actual.mean()) ** 2)
    if total_variation == 0:
        r2 = 1.0 if np.all(residuals == 0.0) else 0.0
    else:
        r2 = 1.0 - float(np.sum(residuals**2) / total_variation)
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(residuals))),
        "median_absolute_error": float(np.median(absolute_errors)),
        "p90_absolute_error": float(np.quantile(absolute_errors, 0.90)),
        "max_absolute_error": float(np.max(absolute_errors)),
        "r2": r2,
    }


def model_comparison_summary(
    metrics: dict[str, dict[str, float]],
    primary_metric: str = "rmse",
) -> dict[str, object]:
    if not metrics:
        raise ValueError("metrics must include at least one model")

    rows = []
    for model_name, model_metrics in metrics.items():
        if primary_metric not in model_metrics:
            raise ValueError(f"{model_name} metrics are missing {primary_metric}")
        value = float(model_metrics[primary_metric])
        if not np.isfinite(value):
            raise ValueError("primary metric values must be finite")
        rows.append({"model": model_name, primary_metric: value})

    rows.sort(key=lambda row: float(row[primary_metric]))
    summary: dict[str, object] = {
        "primary_metric": primary_metric,
        "winner": rows[0]["model"],
        "ranked": rows,
    }
    if {"ridge", "mlp"}.issubset(metrics):
        ridge_value = float(metrics["ridge"][primary_metric])
        mlp_value = float(metrics["mlp"][primary_metric])
        summary["mlp_delta_vs_ridge"] = mlp_value - ridge_value
        summary["mlp_relative_change_vs_ridge"] = (
            (mlp_value - ridge_value) / max(abs(ridge_value), 1e-12)
        )
    return summary


def paired_bootstrap_comparison(
    targets,
    baseline_predictions,
    candidate_predictions,
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Estimate uncertainty in the candidate-minus-baseline RMSE difference."""

    if samples < 1:
        raise ValueError("samples must be positive")
    actual, baseline = _matching_arrays(targets, baseline_predictions)
    _, candidate = _matching_arrays(targets, candidate_predictions)
    rng = np.random.default_rng(seed)
    deltas = np.empty(samples, dtype=np.float64)
    for sample in range(samples):
        indices = rng.integers(0, len(actual), size=len(actual))
        baseline_rmse = np.sqrt(np.mean((baseline[indices] - actual[indices]) ** 2))
        candidate_rmse = np.sqrt(np.mean((candidate[indices] - actual[indices]) ** 2))
        deltas[sample] = candidate_rmse - baseline_rmse

    observed_baseline = float(np.sqrt(np.mean((baseline - actual) ** 2)))
    observed_candidate = float(np.sqrt(np.mean((candidate - actual) ** 2)))
    return {
        "samples": samples,
        "baseline_rmse": observed_baseline,
        "candidate_rmse": observed_candidate,
        "candidate_minus_baseline_rmse": observed_candidate - observed_baseline,
        "delta_ci95_low": float(np.quantile(deltas, 0.025)),
        "delta_ci95_high": float(np.quantile(deltas, 0.975)),
        "probability_candidate_better": float(np.mean(deltas < 0.0)),
    }


def residual_summary(targets, predictions) -> dict[str, float]:
    actual, estimated = _matching_arrays(targets, predictions)
    residuals = estimated - actual
    return {
        "mean_residual": float(np.mean(residuals)),
        "median_residual": float(np.median(residuals)),
        "residual_std": float(np.std(residuals)),
        "p10_residual": float(np.percentile(residuals, 10)),
        "p90_residual": float(np.percentile(residuals, 90)),
        "max_abs_residual": float(np.max(np.abs(residuals))),
    }


def training_convergence_summary(history: list[dict[str, float]]) -> dict[str, float | int]:
    if not history:
        raise ValueError("history must contain at least one epoch")
    required = {"epoch", "train_loss", "validation_loss", "gradient_norm", "learning_rate"}
    missing = sorted(required - set(history[0]))
    if missing:
        raise ValueError(f"history rows are missing fields: {missing}")

    train_loss = np.asarray([row["train_loss"] for row in history], dtype=np.float64)
    validation_loss = np.asarray([row["validation_loss"] for row in history], dtype=np.float64)
    gradient_norms = np.asarray(
        [row["gradient_norm"] for row in history],
        dtype=np.float64,
    )
    learning_rates = np.asarray(
        [row["learning_rate"] for row in history],
        dtype=np.float64,
    )
    if not all(
        np.all(np.isfinite(values))
        for values in (train_loss, validation_loss, gradient_norms, learning_rates)
    ):
        raise ValueError("training history values must be finite")

    best_index = int(np.argmin(validation_loss))
    initial_train = max(float(train_loss[0]), 1e-12)
    initial_validation = max(float(validation_loss[0]), 1e-12)
    return {
        "epochs_ran": int(len(history)),
        "best_epoch": int(history[best_index]["epoch"]),
        "initial_train_loss": float(train_loss[0]),
        "final_train_loss": float(train_loss[-1]),
        "best_validation_loss": float(validation_loss[best_index]),
        "final_validation_loss": float(validation_loss[-1]),
        "train_loss_reduction": float((train_loss[0] - train_loss[-1]) / initial_train),
        "validation_loss_reduction": float(
            (validation_loss[0] - validation_loss[best_index]) / initial_validation
        ),
        "best_generalization_gap": float(validation_loss[best_index] - train_loss[best_index]),
        "mean_gradient_norm": float(np.mean(gradient_norms)),
        "max_gradient_norm": float(np.max(gradient_norms)),
        "final_gradient_norm": float(gradient_norms[-1]),
        "final_learning_rate": float(learning_rates[-1]),
    }


def empirical_interval_summary(
    targets,
    predictions,
    coverage: float = 0.90,
) -> dict[str, float]:
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be between 0 and 1")
    actual, estimated = _matching_arrays(targets, predictions)
    absolute_errors = np.abs(estimated - actual)
    radius = float(np.quantile(absolute_errors, coverage))
    covered = np.abs(estimated - actual) <= radius
    return {
        "target_coverage": float(coverage),
        "observed_coverage": float(np.mean(covered)),
        "interval_radius": radius,
        "mean_interval_width": float(2.0 * radius),
    }


def _higher_quantile(values: np.ndarray, level: float) -> float:
    try:
        return float(np.quantile(values, level, method="higher"))
    except TypeError:
        return float(np.quantile(values, level, interpolation="higher"))


def split_conformal_interval_summary(
    calibration_targets,
    calibration_predictions,
    test_targets,
    test_predictions,
    coverage: float = 0.90,
) -> dict[str, float | int]:
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be between 0 and 1")
    calibration_actual, calibration_estimated = _matching_arrays(
        calibration_targets,
        calibration_predictions,
    )
    test_actual, test_estimated = _matching_arrays(test_targets, test_predictions)

    calibration_errors = np.abs(calibration_estimated - calibration_actual)
    finite_sample_level = min(
        1.0,
        np.ceil((len(calibration_errors) + 1) * coverage) / len(calibration_errors),
    )
    radius = _higher_quantile(calibration_errors, finite_sample_level)
    test_errors = np.abs(test_estimated - test_actual)
    covered = test_errors <= radius
    return {
        "target_coverage": float(coverage),
        "observed_coverage": float(np.mean(covered)),
        "undercoverage": float(max(0.0, coverage - np.mean(covered))),
        "interval_radius": radius,
        "mean_interval_width": float(2.0 * radius),
        "calibration_examples": int(len(calibration_errors)),
        "test_examples": int(len(test_errors)),
        "quantile_level": float(finite_sample_level),
    }


def conformal_interval_score(
    calibration_targets,
    calibration_predictions,
    test_targets,
    test_predictions,
    coverage: float = 0.90,
) -> dict[str, float]:
    """Score conformal intervals by combining width and miss penalties."""

    summary = split_conformal_interval_summary(
        calibration_targets,
        calibration_predictions,
        test_targets,
        test_predictions,
        coverage=coverage,
    )
    actual, estimated = _matching_arrays(test_targets, test_predictions)
    radius = float(summary["interval_radius"])
    lower = estimated - radius
    upper = estimated + radius
    alpha = 1.0 - coverage
    scores = upper - lower
    scores += (2.0 / alpha) * (lower - actual) * (actual < lower)
    scores += (2.0 / alpha) * (actual - upper) * (actual > upper)
    return {
        "target_coverage": float(coverage),
        "observed_coverage": float(summary["observed_coverage"]),
        "mean_interval_width": float(summary["mean_interval_width"]),
        "mean_interval_score": float(np.mean(scores)),
        "median_interval_score": float(np.median(scores)),
        "miss_rate": float(np.mean((actual < lower) | (actual > upper))),
    }


def interval_calibration_curve(
    calibration_targets,
    calibration_predictions,
    test_targets,
    test_predictions,
    coverages: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90, 0.95),
) -> list[dict[str, float | int]]:
    if not coverages:
        raise ValueError("coverages must not be empty")
    rows = []
    for coverage in coverages:
        rows.append(
            split_conformal_interval_summary(
                calibration_targets,
                calibration_predictions,
                test_targets,
                test_predictions,
                coverage=coverage,
            )
        )
    return rows


def conditional_conformal_coverage(
    calibration_targets,
    calibration_predictions,
    test_targets,
    test_predictions,
    coverage: float = 0.90,
    bins: int = 4,
) -> dict[str, object]:
    """Audit split-conformal coverage across prediction ranges."""

    if bins < 2:
        raise ValueError("bins must be at least 2")
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be between 0 and 1")
    calibration_actual, calibration_estimated = _matching_arrays(
        calibration_targets,
        calibration_predictions,
    )
    test_actual, test_estimated = _matching_arrays(test_targets, test_predictions)
    calibration_errors = np.abs(calibration_estimated - calibration_actual)
    quantile_level = min(
        1.0,
        np.ceil((len(calibration_errors) + 1) * coverage) / len(calibration_errors),
    )
    radius = _higher_quantile(calibration_errors, quantile_level)
    edges = np.unique(np.quantile(test_estimated, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) == 1:
        edges = np.array([edges[0], edges[0]])
    rows = []
    for index in range(len(edges) - 1):
        left, right = edges[index], edges[index + 1]
        active = (test_estimated >= left) & (
            test_estimated <= right if index == len(edges) - 2 else test_estimated < right
        )
        if not np.any(active):
            continue
        observed = float(np.mean(np.abs(test_estimated[active] - test_actual[active]) <= radius))
        rows.append(
            {
                "bin": index + 1,
                "prediction_min": float(left),
                "prediction_max": float(right),
                "examples": int(active.sum()),
                "observed_coverage": observed,
                "coverage_gap": float(observed - coverage),
            }
        )

    worst = min((float(row["observed_coverage"]) for row in rows), default=0.0)
    return {
        "target_coverage": float(coverage),
        "interval_radius": float(radius),
        "bins_requested": int(bins),
        "bins_observed": int(len(rows)),
        "worst_bin_coverage": worst,
        "worst_bin_undercoverage": float(max(0.0, coverage - worst)),
        "bins": rows,
    }


def binned_residual_summary(
    targets,
    predictions,
    bins: int = 4,
) -> list[dict[str, float | int]]:
    if bins < 1:
        raise ValueError("bins must be at least 1")
    actual, estimated = _matching_arrays(targets, predictions)
    residuals = estimated - actual

    if float(actual.min()) == float(actual.max()):
        edges = np.array([actual.min(), actual.max()], dtype=np.float64)
    else:
        edges = np.linspace(actual.min(), actual.max(), bins + 1)

    rows = []
    for index in range(len(edges) - 1):
        left = edges[index]
        right = edges[index + 1]
        if index == len(edges) - 2:
            mask = (actual >= left) & (actual <= right)
        else:
            mask = (actual >= left) & (actual < right)
        if not np.any(mask):
            continue

        bin_residuals = residuals[mask]
        rows.append(
            {
                "bin": index + 1,
                "target_min": float(left),
                "target_max": float(right),
                "examples": int(np.sum(mask)),
                "mean_actual": float(np.mean(actual[mask])),
                "mean_prediction": float(np.mean(estimated[mask])),
                "mean_residual": float(np.mean(bin_residuals)),
                "mae": float(np.mean(np.abs(bin_residuals))),
            }
        )
    return rows


def save_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def save_training_plot(history: list[dict[str, float]], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    validation_loss = [row["validation_loss"] for row in history]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epochs, train_loss, label="train")
    axis.plot(epochs, validation_loss, label="validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE on scaled target")
    axis.set_title("JAX MLP training history")
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_interval_calibration_plot(
    curves: dict[str, list[dict[str, float | int]]],
    path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(5.5, 4))
    axis.plot([0.45, 1.0], [0.45, 1.0], "--", color="gray", linewidth=1, label="ideal")
    for name, rows in curves.items():
        target = [float(row["target_coverage"]) for row in rows]
        observed = [float(row["observed_coverage"]) for row in rows]
        axis.plot(target, observed, marker="o", label=name)
    axis.set_xlim(0.45, 1.0)
    axis.set_ylim(0.45, 1.0)
    axis.set_xlabel("Requested coverage")
    axis.set_ylabel("Observed test coverage")
    axis.set_title("Split-conformal interval calibration")
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_importance_plot(
    rows: list[dict[str, float | int | str]],
    path: Path,
    title: str = "Permutation feature importance",
) -> None:
    top_rows = rows[: min(10, len(rows))]
    labels = [str(row["feature"]) for row in top_rows]
    values = [float(row["mean_mse_increase"]) for row in top_rows]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.barh(labels[::-1], values[::-1])
    axis.set_xlabel("MSE increase after permutation")
    axis.set_title(title)
    axis.axvline(0.0, color="black", linewidth=1)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_residual_plot(targets, predictions, path: Path) -> None:
    actual = np.asarray(targets, dtype=np.float64)
    residuals = np.asarray(predictions, dtype=np.float64) - actual
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.scatter(actual, residuals, alpha=0.75, edgecolor="none")
    axis.axhline(0.0, color="black", linewidth=1)
    axis.set_xlabel("Actual target")
    axis.set_ylabel("Prediction residual")
    axis.set_title("MLP residuals on test set")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
