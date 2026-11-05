from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from .advanced_diagnostics import (
    empirical_ntk_spectrum,
    gradient_noise_scale,
    hessian_trace_estimate,
    loss_landscape_profile,
    residual_distribution_report,
    ridge_influence_report,
    ridge_leverage_report,
    target_quantile_error_report,
)
from .baseline import fit_ridge, predict_ridge, select_ridge_alpha
from .config import ExperimentConfig, prepare_output_directories
from .data import load_regression_data
from .diagnostics import (
    design_matrix_report,
    directional_curvature,
    dominant_hessian_eigenvalue,
    feature_correlation_pairs,
    feature_sensitivity,
    integrated_gradient_importance,
    input_gradient_check,
    local_linearization_error,
    minibatch_gradient_agreement,
    per_example_gradient_norms,
    parameter_noise_stability,
    permutation_importance,
)
from .evaluate import (
    binned_residual_summary,
    conditional_conformal_coverage,
    conformal_interval_score,
    empirical_interval_summary,
    interval_calibration_curve,
    model_comparison_summary,
    paired_bootstrap_comparison,
    regression_metrics,
    residual_summary,
    save_importance_plot,
    save_interval_calibration_plot,
    save_json,
    save_residual_plot,
    save_training_plot,
    split_conformal_interval_summary,
    training_convergence_summary,
)
from .model import init_mlp, parameter_count, predict_batch, save_parameters
from .train import TrainingConfig, train_model


def _config_payload(config: ExperimentConfig) -> dict:
    payload = asdict(config)
    payload["hidden_dims"] = list(config.hidden_dims)
    payload["ridge_alpha_grid"] = list(config.ridge_alpha_grid)
    payload["output_dir"] = str(config.output_dir)
    payload["report_dir"] = str(config.report_dir)
    return payload


def run(config: ExperimentConfig) -> dict:
    prepare_output_directories(config)
    data = load_regression_data(
        seed=config.seed,
        validation_size=config.validation_size,
        test_size=config.test_size,
    )
    key = jax.random.PRNGKey(config.seed)
    model_key, training_key = jax.random.split(key)

    ridge_alphas = config.ridge_alpha_grid or (config.ridge_alpha,)
    ridge_parameters, ridge_selection = select_ridge_alpha(
        data.x_train,
        data.y_train,
        data.x_validation,
        data.y_validation,
        ridge_alphas,
    )
    ridge_validation_predictions = np.asarray(
        predict_ridge(ridge_parameters, data.x_validation)
    )
    ridge_predictions = np.asarray(predict_ridge(ridge_parameters, data.x_test))

    parameters = init_mlp(
        input_dim=data.x_train.shape[1],
        hidden_dims=config.hidden_dims,
        key=model_key,
    )
    training = train_model(
        parameters=parameters,
        features=data.x_train,
        targets=data.y_train,
        validation_features=data.x_validation,
        validation_targets=data.y_validation,
        config=TrainingConfig(
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            momentum=config.momentum,
            l2_penalty=config.l2_penalty,
            patience=config.patience,
            gradient_clip=config.gradient_clip,
            warmup_epochs=config.warmup_epochs,
            final_learning_rate_ratio=config.final_learning_rate_ratio,
            loss=config.loss,
            huber_delta=config.huber_delta,
        ),
        key=training_key,
    )
    mlp_validation_predictions = np.asarray(
        predict_batch(training.parameters, data.x_validation)
    )
    mlp_predictions = np.asarray(predict_batch(training.parameters, data.x_test))

    validation_targets = data.inverse_target(data.y_validation)
    ridge_validation_predictions = data.inverse_target(ridge_validation_predictions)
    mlp_validation_predictions = data.inverse_target(mlp_validation_predictions)
    actual_targets = data.inverse_target(data.y_test)
    ridge_predictions = data.inverse_target(ridge_predictions)
    mlp_predictions = data.inverse_target(mlp_predictions)
    metrics = {
        "ridge": regression_metrics(actual_targets, ridge_predictions),
        "mlp": regression_metrics(actual_targets, mlp_predictions),
    }
    comparison_report = model_comparison_summary(metrics, primary_metric="rmse")
    bootstrap_comparison = paired_bootstrap_comparison(
        actual_targets,
        ridge_predictions,
        mlp_predictions,
        seed=config.seed,
    )
    residuals = pd.DataFrame(
        {
            "actual": actual_targets,
            "ridge_prediction": ridge_predictions,
            "ridge_residual": ridge_predictions - actual_targets,
            "mlp_prediction": mlp_predictions,
            "mlp_residual": mlp_predictions - actual_targets,
        }
    )
    residual_report = {
        "ridge": residual_summary(actual_targets, ridge_predictions),
        "mlp": residual_summary(actual_targets, mlp_predictions),
    }
    residual_bins = {
        "ridge": binned_residual_summary(actual_targets, ridge_predictions),
        "mlp": binned_residual_summary(actual_targets, mlp_predictions),
    }
    interval_report = {
        "ridge": empirical_interval_summary(actual_targets, ridge_predictions),
        "mlp": empirical_interval_summary(actual_targets, mlp_predictions),
    }
    conformal_interval_report = {
        "ridge": split_conformal_interval_summary(
            validation_targets,
            ridge_validation_predictions,
            actual_targets,
            ridge_predictions,
        ),
        "mlp": split_conformal_interval_summary(
            validation_targets,
            mlp_validation_predictions,
            actual_targets,
            mlp_predictions,
        ),
    }
    conformal_score_report = {
        "ridge": conformal_interval_score(
            validation_targets,
            ridge_validation_predictions,
            actual_targets,
            ridge_predictions,
        ),
        "mlp": conformal_interval_score(
            validation_targets,
            mlp_validation_predictions,
            actual_targets,
            mlp_predictions,
        ),
    }
    conditional_coverage_report = {
        "ridge": conditional_conformal_coverage(
            validation_targets,
            ridge_validation_predictions,
            actual_targets,
            ridge_predictions,
        ),
        "mlp": conditional_conformal_coverage(
            validation_targets,
            mlp_validation_predictions,
            actual_targets,
            mlp_predictions,
        ),
    }
    interval_calibration = {
        "ridge": interval_calibration_curve(
            validation_targets,
            ridge_validation_predictions,
            actual_targets,
            ridge_predictions,
        ),
        "mlp": interval_calibration_curve(
            validation_targets,
            mlp_validation_predictions,
            actual_targets,
            mlp_predictions,
        ),
    }
    sensitivity_report = {
        "description": (
            "Mean input gradients for the trained MLP on standardized test features. "
            "Values are in the scaled target space used during optimization."
        ),
        "features": feature_sensitivity(
            training.parameters,
            data.x_test,
            data.feature_names,
        ),
    }
    attribution_report = {
        "description": (
            "Integrated gradients from the standardized feature mean to each test example. "
            "The path integral captures nonlinear local contributions from the trained MLP."
        ),
        "features": integrated_gradient_importance(
            training.parameters,
            data.x_test,
            data.feature_names,
        ),
    }
    gradient_check_report = input_gradient_check(
        training.parameters,
        data.x_test,
    )
    linearization_report = local_linearization_error(
        training.parameters,
        data.x_test,
        jax.random.PRNGKey(config.seed + 37),
    )
    example_gradient_report = per_example_gradient_norms(
        training.parameters,
        data.x_test,
        data.y_test,
    )
    gradient_agreement_report = minibatch_gradient_agreement(
        training.parameters,
        data.x_train,
        data.y_train,
        batch_size=config.batch_size,
        loss=config.loss,
        huber_delta=config.huber_delta,
    )
    parameter_stability_report = parameter_noise_stability(
        training.parameters,
        data.x_test,
        jax.random.PRNGKey(config.seed + 31),
    )
    feature_diagnostics = {
        "description": (
            "Numerical checks on the standardized feature matrix. These are useful for "
            "catching collinearity or low-rank structure before interpreting coefficients."
        ),
        "train_design_matrix": design_matrix_report(data.x_train),
        "test_design_matrix": design_matrix_report(data.x_test),
        "top_correlated_pairs": feature_correlation_pairs(data.x_train, data.feature_names),
    }

    def ridge_predict_original(features):
        return data.inverse_target(np.asarray(predict_ridge(ridge_parameters, features)))

    def mlp_predict_original(features):
        return data.inverse_target(np.asarray(predict_batch(training.parameters, features)))

    permutation_report = {
        "description": (
            "Permutation importance on standardized test features. Scores are MSE increases "
            "in the original target scale after one feature column is shuffled."
        ),
        "ridge": permutation_importance(
            data.x_test,
            actual_targets,
            ridge_predict_original,
            data.feature_names,
            repeats=config.permutation_repeats,
            seed=config.seed + 11,
        ),
        "mlp": permutation_importance(
            data.x_test,
            actual_targets,
            mlp_predict_original,
            data.feature_names,
            repeats=config.permutation_repeats,
            seed=config.seed + 17,
        ),
    }
    curvature_report = {
        "description": (
            "Hessian-vector directional curvature of the trained MLP loss on validation data. "
            "The values are computed in the scaled target space and summarize local loss sharpness."
        ),
        "mlp": directional_curvature(
            training.parameters,
            data.x_validation,
            data.y_validation,
            jax.random.PRNGKey(config.seed + 23),
            probes=config.curvature_probes,
            l2_penalty=config.l2_penalty,
        ),
        "dominant_hessian": dominant_hessian_eigenvalue(
            training.parameters,
            data.x_validation,
            data.y_validation,
            jax.random.PRNGKey(config.seed + 29),
            l2_penalty=config.l2_penalty,
        ),
    }
    convergence_report = training_convergence_summary(training.history)
    advanced_diagnostics = {
        "residual_distribution": {
            "ridge": residual_distribution_report(actual_targets, ridge_predictions),
            "mlp": residual_distribution_report(actual_targets, mlp_predictions),
        },
        "target_quantile_errors": {
            "ridge": target_quantile_error_report(actual_targets, ridge_predictions),
            "mlp": target_quantile_error_report(actual_targets, mlp_predictions),
        },
        "ridge_leverage": ridge_leverage_report(
            data.x_train,
            alpha=float(ridge_selection["selected_alpha"]),
        ),
        "ridge_influence": ridge_influence_report(
            data.x_train,
            data.y_train,
            alpha=float(ridge_selection["selected_alpha"]),
        ),
        "hessian_trace": hessian_trace_estimate(
            training.parameters,
            data.x_validation,
            data.y_validation,
            jax.random.PRNGKey(config.seed + 41),
            probes=max(4, config.curvature_probes),
            l2_penalty=config.l2_penalty,
        ),
        "empirical_ntk": empirical_ntk_spectrum(
            training.parameters,
            data.x_validation,
            max_samples=32,
        ),
        "gradient_noise": gradient_noise_scale(
            training.parameters,
            data.x_train,
            data.y_train,
            batch_size=config.batch_size,
            loss=config.loss,
            huber_delta=config.huber_delta,
        ),
        "loss_landscape": loss_landscape_profile(
            training.parameters,
            data.x_validation,
            data.y_validation,
            jax.random.PRNGKey(config.seed + 43),
            l2_penalty=config.l2_penalty,
        ),
    }

    save_parameters(training.parameters, config.output_dir / "mlp_parameters.npz")
    np.save(config.output_dir / "ridge_parameters.npy", np.asarray(ridge_parameters))
    pd.DataFrame(training.history).to_csv(
        config.output_dir / "training_history.csv",
        index=False,
    )
    residuals.to_csv(config.report_dir / "residuals.csv", index=False)
    save_training_plot(training.history, config.report_dir / "training_history.png")
    save_residual_plot(actual_targets, mlp_predictions, config.report_dir / "residuals.png")
    save_interval_calibration_plot(
        interval_calibration,
        config.report_dir / "interval_calibration.png",
    )
    save_importance_plot(
        permutation_report["mlp"],
        config.report_dir / "permutation_importance.png",
    )
    save_json(metrics, config.report_dir / "metrics.json")
    save_json(comparison_report, config.report_dir / "model_comparison.json")
    save_json(bootstrap_comparison, config.report_dir / "bootstrap_comparison.json")
    save_json(ridge_selection, config.report_dir / "ridge_regularization_path.json")
    save_json(residual_report, config.report_dir / "residual_summary.json")
    save_json(residual_bins, config.report_dir / "residual_bins.json")
    save_json(interval_report, config.report_dir / "interval_summary.json")
    save_json(conformal_interval_report, config.report_dir / "conformal_intervals.json")
    save_json(conformal_score_report, config.report_dir / "conformal_interval_scores.json")
    save_json(conditional_coverage_report, config.report_dir / "conditional_coverage.json")
    save_json(interval_calibration, config.report_dir / "interval_calibration.json")
    save_json(sensitivity_report, config.report_dir / "feature_sensitivity.json")
    save_json(attribution_report, config.report_dir / "integrated_gradients.json")
    save_json(gradient_check_report, config.report_dir / "gradient_check.json")
    save_json(linearization_report, config.report_dir / "local_linearization.json")
    save_json(example_gradient_report, config.report_dir / "example_gradient_norms.json")
    save_json(gradient_agreement_report, config.report_dir / "gradient_agreement.json")
    save_json(parameter_stability_report, config.report_dir / "parameter_stability.json")
    save_json(feature_diagnostics, config.report_dir / "feature_diagnostics.json")
    save_json(permutation_report, config.report_dir / "permutation_importance.json")
    save_json(curvature_report, config.report_dir / "curvature.json")
    save_json(convergence_report, config.report_dir / "training_convergence.json")
    save_json(advanced_diagnostics, config.report_dir / "advanced_diagnostics.json")
    save_json(
        {
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
            "samples": {
                "train": len(data.x_train),
                "validation": len(data.x_validation),
                "test": len(data.x_test),
            },
            "feature_names": list(data.feature_names),
            "feature_mean": list(data.feature_mean),
            "feature_scale": list(data.feature_scale),
            "target_mean": data.target_mean,
            "target_scale": data.target_scale,
            "model": {
                "hidden_dims": list(config.hidden_dims),
                "parameter_count": parameter_count(training.parameters),
                "best_epoch": training.best_epoch,
                "best_validation_loss": training.best_validation_loss,
                "loss": config.loss,
                "huber_delta": config.huber_delta,
            },
            "metrics": metrics,
            "model_comparison": comparison_report,
            "bootstrap_comparison": bootstrap_comparison,
            "ridge_regularization": ridge_selection,
            "residuals": residual_report,
            "residual_bins": residual_bins,
            "intervals": interval_report,
            "conformal_intervals": conformal_interval_report,
            "conformal_interval_scores": conformal_score_report,
            "conditional_coverage": conditional_coverage_report,
            "top_feature_sensitivity": sensitivity_report["features"][:5],
            "top_integrated_gradients": attribution_report["features"][:5],
            "gradient_check": gradient_check_report,
            "local_linearization": linearization_report,
            "example_gradient_norms": example_gradient_report,
            "gradient_agreement": gradient_agreement_report,
            "parameter_stability": parameter_stability_report,
            "feature_diagnostics": {
                "train_design_matrix": feature_diagnostics["train_design_matrix"],
                "top_correlated_pairs": feature_diagnostics["top_correlated_pairs"][:5],
            },
            "top_permutation_importance": permutation_report["mlp"][:5],
            "curvature": curvature_report,
            "training_convergence": convergence_report,
            "advanced_diagnostics": advanced_diagnostics,
        },
        config.report_dir / "run_summary.json",
    )
    save_json(_config_payload(config), config.report_dir / "run_config.json")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the JAX regression pipeline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=[64, 32])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.90)
    parser.add_argument("--l2-penalty", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--gradient-clip", type=float)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--final-learning-rate-ratio", type=float, default=1.0)
    parser.add_argument("--loss", choices=["mse", "huber", "pseudo_huber"], default="mse")
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--ridge-alpha-grid", nargs="*", type=float, default=[])
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--curvature-probes", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    values = vars(args).copy()
    values["hidden_dims"] = tuple(values["hidden_dims"])
    values["ridge_alpha_grid"] = tuple(values["ridge_alpha_grid"])
    return ExperimentConfig(**values)


if __name__ == "__main__":
    run(config_from_args(build_parser().parse_args()))
