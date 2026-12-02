from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from jax_regression.advanced_diagnostics import (
    empirical_ntk_spectrum,
    gradient_noise_scale,
    loss_landscape_profile,
    hessian_trace_estimate,
    residual_distribution_report,
    ridge_influence_report,
    ridge_leverage_report,
    target_quantile_error_report,
)
from jax_regression.baseline import fit_ridge, predict_ridge, select_ridge_alpha
from jax_regression.config import ExperimentConfig
from jax_regression.data import load_regression_data
from jax_regression.diagnostics import (
    design_matrix_report,
    dominant_hessian_eigenvalue,
    directional_curvature,
    feature_correlation_pairs,
    feature_sensitivity,
    integrated_gradient_importance,
    input_gradient_check,
    local_linearization_error,
    minibatch_gradient_agreement,
    per_example_gradient_norms,
    parameter_noise_stability,
    permutation_importance,
    random_parameter_direction,
    tree_dot,
)
from jax_regression.evaluate import (
    binned_residual_summary,
    conditional_conformal_coverage,
    conformal_interval_score,
    empirical_interval_summary,
    interval_calibration_curve,
    model_comparison_summary,
    paired_bootstrap_comparison,
    regression_metrics,
    residual_summary,
    split_conformal_interval_summary,
    training_convergence_summary,
)
from jax_regression.model import (
    init_mlp,
    load_parameters,
    parameter_count,
    predict_batch,
    save_parameters,
)
from jax_regression.train import (
    TrainingConfig,
    clip_gradients,
    learning_rate_for_epoch,
    regression_loss,
    train_model,
    tree_l2_norm,
)


@pytest.mark.parametrize("field,value", [
    ("validation_size", float("nan")),
    ("learning_rate", float("inf")),
    ("momentum", float("nan")),
    ("l2_penalty", float("nan")),
    ("gradient_clip", float("inf")),
    ("final_learning_rate_ratio", float("nan")),
])
def test_experiment_config_rejects_nonfinite_training_values(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        ExperimentConfig(**{field: value})


def test_data_split_and_scaling_are_deterministic() -> None:
    first = load_regression_data(seed=7)
    second = load_regression_data(seed=7)

    assert first.x_train.shape == (265, 10)
    assert first.x_validation.shape == (88, 10)
    assert first.x_test.shape == (89, 10)
    np.testing.assert_allclose(first.x_train, second.x_train)
    np.testing.assert_allclose(first.y_test, second.y_test)
    np.testing.assert_allclose(first.x_train.mean(axis=0), 0, atol=1e-6)


def test_data_loader_accepts_custom_split_sizes() -> None:
    data = load_regression_data(seed=7, validation_size=0.10, test_size=0.30)

    assert len(data.x_train) + len(data.x_validation) + len(data.x_test) == 442
    assert len(data.x_validation) < len(data.x_test)


@pytest.mark.parametrize("validation_size,test_size", [(float("nan"), 0.2), (0.2, float("inf"))])
def test_data_loader_rejects_nonfinite_split_fractions(validation_size: float, test_size: float) -> None:
    with pytest.raises(ValueError, match="validation_size"):
        load_regression_data(validation_size=validation_size, test_size=test_size)


def test_ridge_baseline_matches_linear_relationship() -> None:
    features = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    targets = 2 * features[:, 0] + 1
    parameters = fit_ridge(features, targets, alpha=0.0)
    predictions = predict_ridge(parameters, features)
    np.testing.assert_allclose(predictions, targets, atol=1e-5)


def test_ridge_baseline_validates_input_shapes() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        fit_ridge(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="same number"):
        fit_ridge(np.ones((3, 2)), np.ones(2))
    with pytest.raises(ValueError, match="alpha"):
        fit_ridge(np.ones((3, 2)), np.ones(3), alpha=-0.1)
    with pytest.raises(ValueError, match="one coefficient"):
        predict_ridge(np.ones(2), np.ones((3, 2)))


def test_ridge_rejects_nonfinite_training_and_prediction_inputs() -> None:
    features = np.array([[0.0], [1.0]], dtype=np.float32)
    targets = np.array([0.0, 1.0], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        fit_ridge(features, targets, alpha=np.nan)
    with pytest.raises(ValueError, match="finite"):
        fit_ridge(np.array([[np.inf], [1.0]]), targets)
    with pytest.raises(ValueError, match="finite"):
        fit_ridge(features, np.array([0.0, np.nan]))
    with pytest.raises(ValueError, match="finite"):
        predict_ridge(np.array([1.0, np.inf]), features)


def test_ridge_alpha_selection_reports_validation_path() -> None:
    train_x = np.arange(8, dtype=np.float32).reshape(-1, 1)
    train_y = 3.0 * train_x[:, 0] - 2.0
    validation_x = np.array([[8.0], [9.0]], dtype=np.float32)
    validation_y = 3.0 * validation_x[:, 0] - 2.0

    parameters, report = select_ridge_alpha(
        train_x,
        train_y,
        validation_x,
        validation_y,
        (0.0, 1.0, 10.0),
    )

    assert report["selected_alpha"] == 0.0
    assert len(report["candidates"]) == 3
    np.testing.assert_allclose(predict_ridge(parameters, validation_x), validation_y, atol=1e-4)


def test_conditional_coverage_reports_constant_prediction_bin() -> None:
    report = conditional_conformal_coverage(
        np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]),
        np.array([2.0, 4.0]), np.array([2.0, 2.0]), coverage=0.8,
    )

    assert len(report["bins"]) == 1
    assert report["bins"][0]["examples"] == 2
    assert report["worst_bin_coverage"] == report["bins"][0]["observed_coverage"]


def test_paired_bootstrap_detects_better_candidate() -> None:
    targets = np.linspace(-2.0, 2.0, 40)
    baseline = targets + np.linspace(-1.0, 1.0, 40)
    candidate = targets + 0.1

    report = paired_bootstrap_comparison(
        targets,
        baseline,
        candidate,
        samples=300,
        seed=8,
    )

    assert report["candidate_minus_baseline_rmse"] < 0
    assert report["delta_ci95_high"] < 0
    assert report["probability_candidate_better"] > 0.95


def test_mlp_shapes_and_parameter_count() -> None:
    parameters = init_mlp(3, (8, 4), jax.random.PRNGKey(0))
    predictions = predict_batch(parameters, np.zeros((5, 3), dtype=np.float32))
    assert predictions.shape == (5,)
    assert parameter_count(parameters) == 73


def test_mlp_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="input_dim"):
        init_mlp(0, (4,), jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="hidden_dims"):
        init_mlp(2, (), jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="hidden_dims"):
        init_mlp(2, (0,), jax.random.PRNGKey(0))


def test_saved_parameters_round_trip(tmp_path) -> None:
    parameters = init_mlp(3, (5,), jax.random.PRNGKey(4))
    checkpoint = tmp_path / "parameters.npz"
    save_parameters(parameters, checkpoint)

    restored = load_parameters(checkpoint)
    features = np.ones((4, 3), dtype=np.float32)
    np.testing.assert_allclose(
        predict_batch(parameters, features),
        predict_batch(restored, features),
    )


def test_load_parameters_rejects_incompatible_layers(tmp_path) -> None:
    checkpoint = tmp_path / "bad.npz"
    np.savez(
        checkpoint,
        layer_0_weights=np.ones((3, 4), dtype=np.float32),
        layer_0_bias=np.ones(4, dtype=np.float32),
        layer_1_weights=np.ones((3, 1), dtype=np.float32),
        layer_1_bias=np.ones(1, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="dimensions do not line up"):
        load_parameters(checkpoint)


def test_save_parameters_rejects_nonfinite_checkpoint(tmp_path) -> None:
    path = tmp_path / "invalid.npz"
    parameters = ({"weights": jnp.array([[jnp.nan]]), "bias": jnp.zeros(1)},)

    with pytest.raises(ValueError, match="finite"):
        save_parameters(parameters, path)
    assert not path.exists()


def test_load_parameters_rejects_zero_width_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "empty_input.npz"
    np.savez(
        checkpoint,
        layer_0_weights=np.empty((0, 1), dtype=np.float32),
        layer_0_bias=np.zeros(1, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="positive input and output widths"):
        load_parameters(checkpoint)


@pytest.mark.parametrize("field,value", [
    ("learning_rate", float("nan")),
    ("momentum", float("inf")),
    ("l2_penalty", float("nan")),
    ("gradient_clip", float("inf")),
    ("huber_delta", float("nan")),
])
def test_direct_training_rejects_nonfinite_optimizer_settings(field: str, value: float) -> None:
    features = np.ones((2, 1), dtype=np.float32)
    parameters = init_mlp(1, (4,), jax.random.PRNGKey(3))
    with pytest.raises(ValueError):
        train_model(
            parameters, features, np.ones(2, dtype=np.float32),
            features, np.ones(2, dtype=np.float32),
            TrainingConfig(epochs=1, **{field: value}), jax.random.PRNGKey(4),
        )


def test_training_improves_a_small_regression_problem() -> None:
    features = np.linspace(-1, 1, 24, dtype=np.float32).reshape(-1, 1)
    targets = (0.75 * features[:, 0] - 0.25).astype(np.float32)
    parameters = init_mlp(1, (8,), jax.random.PRNGKey(1))
    result = train_model(
        parameters,
        features,
        targets,
        features,
        targets,
        TrainingConfig(epochs=20, batch_size=8, learning_rate=0.05, patience=20),
        jax.random.PRNGKey(2),
    )
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
    assert result.best_epoch >= 1
    assert result.best_validation_loss == pytest.approx(
        result.history[result.best_epoch - 1]["validation_loss"]
    )
    assert "gradient_norm" in result.history[-1]
    assert "learning_rate" in result.history[-1]


def test_training_rejects_bad_arrays_before_jit() -> None:
    parameters = init_mlp(1, (4,), jax.random.PRNGKey(3))
    with pytest.raises(ValueError, match="same rows"):
        train_model(
            parameters,
            np.ones((3, 1), dtype=np.float32),
            np.ones(2, dtype=np.float32),
            np.ones((2, 1), dtype=np.float32),
            np.ones(2, dtype=np.float32),
            TrainingConfig(epochs=2),
            jax.random.PRNGKey(4),
        )
    invalid = np.ones((2, 1), dtype=np.float32)
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        train_model(
            parameters,
            invalid,
            np.ones(2, dtype=np.float32),
            np.ones((2, 1), dtype=np.float32),
            np.ones(2, dtype=np.float32),
            TrainingConfig(epochs=2),
            jax.random.PRNGKey(4),
        )


def test_huber_loss_downweights_large_residuals() -> None:
    parameters = (
        {
            "weights": jnp.array([[0.0]], dtype=jnp.float32),
            "bias": jnp.zeros((1,), dtype=jnp.float32),
        },
    )
    features = np.ones((2, 1), dtype=np.float32)
    targets = np.array([0.5, 5.0], dtype=np.float32)

    mse = regression_loss(parameters, features, targets, loss="mse")
    huber = regression_loss(parameters, features, targets, loss="huber", huber_delta=1.0)

    assert float(huber) < float(mse)
    assert float(huber) == pytest.approx(2.3125)


def test_pseudo_huber_is_smooth_and_robust_to_outliers() -> None:
    parameters = ({"weights": jnp.zeros((1, 1)), "bias": jnp.zeros(1)},)
    features = jnp.zeros((2, 1))
    targets = jnp.array([0.0, 10.0])

    robust = regression_loss(parameters, features, targets, loss="pseudo_huber", huber_delta=1.0)
    mse = regression_loss(parameters, features, targets, loss="mse")

    assert float(robust) > 0
    assert float(robust) < float(mse)


def test_learning_rate_schedule_warms_up_and_decays() -> None:
    config = TrainingConfig(
        epochs=6,
        learning_rate=0.1,
        warmup_epochs=2,
        final_learning_rate_ratio=0.1,
    )

    values = [learning_rate_for_epoch(epoch, config) for epoch in range(1, 7)]

    assert values[0] == pytest.approx(0.05)
    assert values[1] == pytest.approx(0.10)
    assert values[-1] == pytest.approx(0.01)
    assert values[2] > values[3] > values[4] > values[5]


def test_gradient_clipping_rescales_large_updates() -> None:
    gradients = ({"weights": jnp.array([3.0, 4.0], dtype=jnp.float32)},)
    clipped, norm = clip_gradients(gradients, max_norm=1.0)

    assert float(norm) == pytest.approx(5.0)
    assert float(tree_l2_norm(clipped)) == pytest.approx(1.0)


def test_metrics_include_standard_regression_values() -> None:
    metrics = regression_metrics(np.array([1.0, 2.0]), np.array([1.0, 3.0]))
    assert metrics["mse"] == 0.5
    assert metrics["rmse"] == pytest.approx(np.sqrt(0.5))
    assert metrics["mae"] == 0.5
    assert metrics["median_absolute_error"] == 0.5
    assert metrics["p90_absolute_error"] == pytest.approx(0.9)
    assert metrics["max_absolute_error"] == 1.0


def test_constant_target_r2_requires_exact_predictions() -> None:
    targets = np.array([1.0, 1.0, 1.0])
    assert regression_metrics(targets, targets)["r2"] == 1.0
    assert regression_metrics(targets, targets + 1e-9)["r2"] == 0.0


def test_residual_distribution_exposes_directional_bias() -> None:
    targets = np.array([0.0, 1.0, 2.0, 3.0])
    predictions = np.array([0.0, 0.5, 1.0, 2.0])

    report = residual_distribution_report(targets, predictions)

    assert report["n_samples"] == 4
    assert report["mean_residual"] < 0.0
    assert report["underprediction_rate"] == pytest.approx(0.75)
    assert np.isfinite(report["excess_kurtosis"])


def test_target_quantile_report_finds_high_target_error() -> None:
    targets = np.arange(8, dtype=float)
    predictions = targets.copy()
    predictions[-2:] -= 3.0

    report = target_quantile_error_report(targets, predictions, bins=4)

    assert report["populated_bins"] == 4
    assert report["bins"][-1]["mae"] > report["bins"][0]["mae"]
    assert sum(row["count"] for row in report["bins"]) == len(targets)


def test_ridge_leverage_surfaces_an_extreme_design_row() -> None:
    features = np.array([[0.0], [0.1], [-0.1], [0.2], [8.0]])

    report = ridge_leverage_report(features, alpha=0.1, top_k=2)

    assert report["top_observations"][0]["index"] == 4
    assert report["max_leverage"] > report["mean_leverage"]
    assert 0.0 < report["effective_parameters"] <= 2.0


def test_ridge_influence_ranks_a_response_outlier_first() -> None:
    features = np.arange(10, dtype=float).reshape(-1, 1)
    targets = 2.0 * features[:, 0] + 1.0
    targets[5] += 20.0

    report = ridge_influence_report(features, targets, top_k=3)

    assert report["top_observations"][0]["index"] == 5
    assert report["influential_count"] >= 1
    assert report["max_cooks_distance"] > report["influence_threshold"]


def test_hessian_trace_matches_a_small_linear_problem() -> None:
    parameters = (
        {
            "weights": jnp.array([[0.5]], dtype=jnp.float32),
            "bias": jnp.array([0.0], dtype=jnp.float32),
        },
    )
    features = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
    targets = np.array([-1.0, 0.0, 1.0], dtype=np.float32)

    report = hessian_trace_estimate(
        parameters,
        features,
        targets,
        jax.random.PRNGKey(8),
        probes=128,
    )

    assert report["trace_estimate"] == pytest.approx(10 / 3, abs=0.2)
    assert report["standard_error"] >= 0.0


def test_empirical_ntk_reports_linear_model_rank() -> None:
    parameters = (
        {
            "weights": jnp.array([[1.0]], dtype=jnp.float32),
            "bias": jnp.array([0.0], dtype=jnp.float32),
        },
    )
    features = np.array([[-1.0], [0.0], [1.0], [2.0]], dtype=np.float32)

    report = empirical_ntk_spectrum(parameters, features)

    assert report["samples"] == 4
    assert report["parameters"] == 2
    assert report["numerical_rank"] == 2
    assert 1.0 <= report["stable_rank"] <= report["numerical_rank"]
    assert 0.0 < report["top_five_spectral_mass"] <= 1.0
    assert report["top_eigenvalues"][0] > report["top_eigenvalues"][1] > 0.0


def test_gradient_noise_scale_is_zero_for_repeated_examples() -> None:
    parameters = (
        {
            "weights": jnp.array([[0.5]], dtype=jnp.float32),
            "bias": jnp.array([0.0], dtype=jnp.float32),
        },
    )
    features = np.ones((8, 1), dtype=np.float32)
    targets = np.full(8, 2.0, dtype=np.float32)

    report = gradient_noise_scale(parameters, features, targets, batch_size=2)

    assert report["batches"] == 4
    assert report["gradient_variance"] == pytest.approx(0.0, abs=1e-8)
    assert report["noise_scale"] == pytest.approx(0.0, abs=1e-8)


def test_loss_landscape_profile_has_minimum_at_linear_solution() -> None:
    parameters = (
        {
            "weights": jnp.array([[1.0]], dtype=jnp.float32),
            "bias": jnp.array([0.0], dtype=jnp.float32),
        },
    )
    features = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
    targets = features[:, 0]

    report = loss_landscape_profile(
        parameters,
        features,
        targets,
        jax.random.PRNGKey(19),
    )

    assert report["center_loss"] == pytest.approx(0.0, abs=1e-8)
    assert report["min_loss_increase"] > 0.0
    assert len(report["profile"]) == 5


def test_metrics_reject_bad_inputs() -> None:
    with pytest.raises(ValueError, match="same shape"):
        regression_metrics(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="must not be empty"):
        regression_metrics(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="finite"):
        regression_metrics(np.array([1.0]), np.array([np.nan]))


def test_metrics_handle_constant_targets() -> None:
    perfect = regression_metrics(np.array([2.0, 2.0]), np.array([2.0, 2.0]))
    imperfect = regression_metrics(np.array([2.0, 2.0]), np.array([2.0, 3.0]))

    assert perfect["r2"] == 1.0
    assert imperfect["r2"] == 0.0


def test_model_comparison_summary_ranks_by_primary_metric() -> None:
    summary = model_comparison_summary(
        {
            "ridge": {"rmse": 4.0, "mae": 3.0},
            "mlp": {"rmse": 3.0, "mae": 2.5},
        }
    )

    assert summary["winner"] == "mlp"
    assert summary["mlp_delta_vs_ridge"] == pytest.approx(-1.0)
    assert summary["mlp_relative_change_vs_ridge"] == pytest.approx(-0.25)


def test_model_comparison_summary_requires_primary_metric() -> None:
    with pytest.raises(ValueError, match="missing rmse"):
        model_comparison_summary({"ridge": {"mae": 1.0}})


def test_residual_summary_reports_error_shape() -> None:
    summary = residual_summary(np.array([1.0, 2.0, 3.0]), np.array([1.5, 1.5, 4.0]))

    assert summary["mean_residual"] == pytest.approx(1 / 3)
    assert summary["max_abs_residual"] == 1.0


def test_residual_summary_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="same shape"):
        residual_summary(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="must not be empty"):
        residual_summary(np.array([]), np.array([]))


def test_training_convergence_summary_tracks_best_epoch() -> None:
    summary = training_convergence_summary(
        [
            {
                "epoch": 1.0,
                "train_loss": 4.0,
                "validation_loss": 5.0,
                "gradient_norm": 3.0,
                "learning_rate": 0.1,
            },
            {
                "epoch": 2.0,
                "train_loss": 2.0,
                "validation_loss": 2.5,
                "gradient_norm": 1.0,
                "learning_rate": 0.05,
            },
            {
                "epoch": 3.0,
                "train_loss": 1.5,
                "validation_loss": 2.8,
                "gradient_norm": 0.5,
                "learning_rate": 0.01,
            },
        ]
    )

    assert summary["epochs_ran"] == 3
    assert summary["best_epoch"] == 2
    assert summary["train_loss_reduction"] == pytest.approx(0.625)
    assert summary["mean_gradient_norm"] == pytest.approx(1.5)
    assert summary["max_gradient_norm"] == pytest.approx(3.0)
    assert summary["final_gradient_norm"] == pytest.approx(0.5)


def test_training_convergence_summary_rejects_empty_history() -> None:
    with pytest.raises(ValueError, match="at least one epoch"):
        training_convergence_summary([])


def test_binned_residual_summary_groups_target_ranges() -> None:
    rows = binned_residual_summary(
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([0.5, 1.5, 1.5, 2.5]),
        bins=2,
    )

    assert len(rows) == 2
    assert rows[0]["examples"] == 2
    assert rows[0]["mae"] == 0.5


def test_binned_residual_summary_rejects_bad_bin_count() -> None:
    with pytest.raises(ValueError, match="bins"):
        binned_residual_summary(np.array([1.0]), np.array([1.0]), bins=0)


def test_empirical_interval_summary_uses_residual_quantile() -> None:
    summary = empirical_interval_summary(
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([0.0, 1.0, 3.0, 1.0]),
        coverage=0.50,
    )

    assert summary["target_coverage"] == 0.50
    assert summary["interval_radius"] == pytest.approx(0.5)
    assert summary["observed_coverage"] == pytest.approx(0.5)


def test_empirical_interval_summary_rejects_bad_coverage() -> None:
    with pytest.raises(ValueError, match="coverage"):
        empirical_interval_summary(np.array([1.0]), np.array([1.0]), coverage=1.0)


def test_split_conformal_interval_uses_validation_residuals() -> None:
    summary = split_conformal_interval_summary(
        calibration_targets=np.array([0.0, 1.0, 2.0, 3.0]),
        calibration_predictions=np.array([0.0, 1.25, 2.5, 4.0]),
        test_targets=np.array([10.0, 20.0, 30.0]),
        test_predictions=np.array([10.2, 21.2, 30.7]),
        coverage=0.75,
    )

    assert summary["interval_radius"] == pytest.approx(1.0)
    assert summary["observed_coverage"] == pytest.approx(2 / 3)
    assert summary["calibration_examples"] == 4
    assert summary["test_examples"] == 3


def test_conformal_interval_score_penalizes_misses() -> None:
    report = conformal_interval_score(
        calibration_targets=np.array([0.0, 1.0, 2.0, 3.0]),
        calibration_predictions=np.array([0.0, 1.0, 2.0, 3.5]),
        test_targets=np.array([0.0, 3.0]),
        test_predictions=np.array([0.0, 0.0]),
        coverage=0.75,
    )

    assert report["miss_rate"] == pytest.approx(0.5)
    assert report["mean_interval_score"] > report["mean_interval_width"]


def test_interval_calibration_curve_reports_each_requested_level() -> None:
    rows = interval_calibration_curve(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 1.2, 3.0]),
        np.array([0.0, 1.0]),
        np.array([0.1, 1.6]),
        coverages=(0.50, 0.90),
    )

    assert [row["target_coverage"] for row in rows] == [0.50, 0.90]


def test_conditional_conformal_coverage_audits_prediction_ranges() -> None:
    report = conditional_conformal_coverage(
        calibration_targets=np.array([0.0, 1.0, 2.0, 3.0]),
        calibration_predictions=np.array([0.0, 1.0, 2.0, 3.0]),
        test_targets=np.array([0.0, 1.0, 2.0, 5.0]),
        test_predictions=np.array([0.0, 1.0, 2.0, 3.0]),
        coverage=0.75,
        bins=2,
    )

    assert report["bins_observed"] == 2
    assert report["bins"][0]["observed_coverage"] == 1.0
    assert report["bins"][1]["observed_coverage"] == 0.5
    assert report["worst_bin_undercoverage"] == 0.25


def test_split_conformal_interval_rejects_bad_coverage() -> None:
    with pytest.raises(ValueError, match="coverage"):
        split_conformal_interval_summary(
            np.array([1.0]),
            np.array([1.0]),
            np.array([1.0]),
            np.array([1.0]),
            coverage=0.0,
        )


def test_feature_sensitivity_ranks_input_gradients() -> None:
    parameters = (
        {
            "weights": jnp.array([[2.0], [0.25]], dtype=jnp.float32),
            "bias": jnp.zeros((1,), dtype=jnp.float32),
        },
    )
    features = np.ones((3, 2), dtype=np.float32)
    rows = feature_sensitivity(parameters, features, ("strong", "weak"))

    assert rows[0]["feature"] == "strong"
    assert rows[0]["rank"] == 1
    assert rows[0]["mean_abs_gradient"] == pytest.approx(2.0)


def test_feature_sensitivity_rejects_bad_feature_matrix() -> None:
    parameters = (
        {
            "weights": jnp.array([[1.0]], dtype=jnp.float32),
            "bias": jnp.zeros((1,), dtype=jnp.float32),
        },
    )

    with pytest.raises(ValueError, match="two-dimensional"):
        feature_sensitivity(parameters, np.array([1.0, 2.0]), ("x",))
    with pytest.raises(ValueError, match="at least one row"):
        feature_sensitivity(parameters, np.empty((0, 1), dtype=np.float32), ("x",))
    with pytest.raises(ValueError, match="finite"):
        feature_sensitivity(parameters, np.array([[np.nan]], dtype=np.float32), ("x",))


def test_integrated_gradients_rank_linear_feature_contributions() -> None:
    parameters = (
        {
            "weights": jnp.array([[2.0], [0.25]], dtype=jnp.float32),
            "bias": jnp.zeros((1,), dtype=jnp.float32),
        },
    )
    features = np.array([[2.0, 1.0], [-2.0, 1.0]], dtype=np.float32)

    rows = integrated_gradient_importance(parameters, features, ("strong", "weak"), steps=8)

    assert rows[0]["feature"] == "strong"
    assert rows[0]["mean_abs_attribution"] == pytest.approx(4.0)
    assert sum(row["normalized_importance"] for row in rows) == pytest.approx(1.0)


def test_input_gradient_check_matches_linear_model() -> None:
    parameters = (
        {
            "weights": jnp.array([[1.5], [-0.75]], dtype=jnp.float32),
            "bias": jnp.array([0.2], dtype=jnp.float32),
        },
    )
    features = np.array([[0.2, -1.0], [1.5, 0.4]], dtype=np.float32)

    report = input_gradient_check(parameters, features, epsilon=1e-2)

    assert report["rows_checked"] == 2
    assert report["max_absolute_error"] < 1e-4


def test_local_linearization_is_exact_for_a_linear_model() -> None:
    parameters = (
        {
            "weights": jnp.array([[1.5], [-0.75]], dtype=jnp.float32),
            "bias": jnp.array([0.2], dtype=jnp.float32),
        },
    )
    features = np.array([[0.2, -1.0], [1.5, 0.4]], dtype=np.float32)

    report = local_linearization_error(
        parameters,
        features,
        jax.random.PRNGKey(9),
        perturbation_std=0.1,
    )

    assert report["delta_rmse"] < 1e-6
    assert report["linearized_explained_variance"] > 0.999


def test_per_example_gradient_norms_surface_hard_examples() -> None:
    parameters = ({"weights": jnp.ones((1, 1)), "bias": jnp.zeros(1)},)
    features = np.array([[1.0], [1.0], [1.0]], dtype=np.float32)
    targets = np.array([1.0, 2.0, 10.0], dtype=np.float32)

    report = per_example_gradient_norms(parameters, features, targets)

    assert report["examples"] == 3
    assert report["max_gradient_example"] == 2
    assert report["p90_gradient_norm"] >= report["median_gradient_norm"]


def test_minibatch_gradient_agreement_detects_consistent_linear_signal() -> None:
    parameters = (
        {
            "weights": jnp.array([[1.0]], dtype=jnp.float32),
            "bias": jnp.array([0.0], dtype=jnp.float32),
        },
    )
    features = np.arange(1, 9, dtype=np.float32)[:, None]
    targets = 2.0 * features[:, 0]

    report = minibatch_gradient_agreement(parameters, features, targets, batch_size=2)

    assert report["batches"] == 4
    assert report["mean_cosine_to_full_gradient"] > 0.95
    assert report["gradient_signal_to_noise_ratio"] > 0


def test_parameter_noise_stability_is_seeded_and_finite() -> None:
    parameters = init_mlp(2, (4,), jax.random.PRNGKey(21))
    features = np.ones((6, 2), dtype=np.float32)

    first = parameter_noise_stability(
        parameters, features, jax.random.PRNGKey(22), relative_std=0.02, samples=5
    )
    second = parameter_noise_stability(
        parameters, features, jax.random.PRNGKey(22), relative_std=0.02, samples=5
    )

    assert first == second
    assert first["mean_prediction_rmse"] > 0
    assert first["max_prediction_rmse"] >= first["p95_prediction_rmse"]


def test_feature_correlation_pairs_rank_strong_relationships() -> None:
    features = np.array(
        [
            [0.0, 0.0, 2.0],
            [1.0, 2.0, 1.0],
            [2.0, 4.0, 0.0],
            [3.0, 6.0, -1.0],
        ],
        dtype=np.float32,
    )

    pairs = feature_correlation_pairs(features, ("a", "b", "c"), top_k=2)

    assert pairs[0]["feature_a"] == "a"
    assert pairs[0]["feature_b"] == "b"
    assert pairs[0]["correlation"] == pytest.approx(1.0)
    assert len(pairs) == 2


def test_design_matrix_report_tracks_rank_and_conditioning() -> None:
    features = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 2.0, 1.0],
            [2.0, 4.0, 1.0],
            [3.0, 6.0, 1.0],
        ],
        dtype=np.float32,
    )

    report = design_matrix_report(features)

    assert report["rows"] == 4
    assert report["columns"] == 3
    assert report["rank"] == 1
    assert report["effective_rank"] == pytest.approx(1.0)
    assert report["condition_number"] >= 1.0


def test_permutation_importance_ranks_predictive_feature() -> None:
    features = np.array(
        [
            [0.0, 3.0],
            [1.0, 2.0],
            [2.0, 1.0],
            [3.0, 0.0],
            [4.0, 1.0],
            [5.0, 2.0],
        ],
        dtype=np.float32,
    )
    targets = 2.0 * features[:, 0] + 0.1 * features[:, 1]

    rows = permutation_importance(
        features,
        targets,
        lambda batch: 2.0 * batch[:, 0] + 0.1 * batch[:, 1],
        ("strong", "weak"),
        repeats=4,
        seed=3,
    )

    assert rows[0]["feature"] == "strong"
    assert rows[0]["rank"] == 1
    assert rows[0]["mean_mse_increase"] > rows[1]["mean_mse_increase"]
    assert sum(row["normalized_importance"] for row in rows) == pytest.approx(1.0)


def test_permutation_importance_rejects_bad_predictor_output() -> None:
    features = np.ones((3, 2), dtype=np.float32)
    targets = np.ones(3, dtype=np.float32)

    with pytest.raises(ValueError, match="one prediction"):
        permutation_importance(
            features,
            targets,
            lambda batch: np.ones((len(batch), 1), dtype=np.float32),
            ("x", "y"),
        )


def test_random_parameter_direction_is_unit_norm() -> None:
    parameters = init_mlp(2, (4,), jax.random.PRNGKey(10))
    direction = random_parameter_direction(parameters, jax.random.PRNGKey(11))

    assert float(tree_l2_norm(direction)) == pytest.approx(1.0)
    assert tree_dot(direction, direction) == pytest.approx(1.0)


def test_directional_curvature_reports_finite_values() -> None:
    parameters = init_mlp(2, (4,), jax.random.PRNGKey(12))
    features = np.ones((5, 2), dtype=np.float32)
    targets = np.linspace(-1, 1, 5, dtype=np.float32)

    report = directional_curvature(
        parameters,
        features,
        targets,
        jax.random.PRNGKey(13),
        probes=3,
    )

    assert report["probes"] == 3
    assert np.isfinite(report["mean_directional_curvature"])


def test_dominant_hessian_eigenvalue_converges_for_linear_regression() -> None:
    parameters = (
        {
            "weights": jnp.array([[0.5]], dtype=jnp.float32),
            "bias": jnp.array([0.0], dtype=jnp.float32),
        },
    )
    features = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
    targets = np.array([-1.0, 0.0, 1.0], dtype=np.float32)

    report = dominant_hessian_eigenvalue(
        parameters,
        features,
        targets,
        jax.random.PRNGKey(4),
        iterations=10,
    )

    assert report["dominant_eigenvalue"] > 0
    assert report["eigenpair_residual_norm"] < 0.05


def test_experiment_config_rejects_invalid_learning_rate() -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        ExperimentConfig(learning_rate=0)


def test_experiment_config_rejects_invalid_gradient_clip() -> None:
    with pytest.raises(ValueError, match="gradient_clip"):
        ExperimentConfig(gradient_clip=0)


def test_experiment_config_rejects_bad_schedule() -> None:
    with pytest.raises(ValueError, match="warmup_epochs"):
        ExperimentConfig(epochs=4, warmup_epochs=4)
    with pytest.raises(ValueError, match="final_learning_rate_ratio"):
        ExperimentConfig(final_learning_rate_ratio=1.5)


def test_experiment_config_rejects_bad_loss_settings() -> None:
    with pytest.raises(ValueError, match="loss"):
        ExperimentConfig(loss="mae")
    with pytest.raises(ValueError, match="huber_delta"):
        ExperimentConfig(loss="huber", huber_delta=0)


def test_experiment_config_rejects_invalid_split_sizes() -> None:
    with pytest.raises(ValueError, match="sum to less than 1"):
        ExperimentConfig(validation_size=0.5, test_size=0.5)


def test_experiment_config_rejects_bad_permutation_repeats() -> None:
    with pytest.raises(ValueError, match="permutation_repeats"):
        ExperimentConfig(permutation_repeats=0)


def test_experiment_config_rejects_bad_curvature_probe_count() -> None:
    with pytest.raises(ValueError, match="curvature_probes"):
        ExperimentConfig(curvature_probes=0)
