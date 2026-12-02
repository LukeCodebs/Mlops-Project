"""Stage 4 monitoring, controlled retraining, and holdout prediction flow."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from sklearn.metrics import mean_absolute_error

from .config import REPOSITORY_ROOT, load_params, project_path
from .preprocessing import (
    feature_frame,
    load_cleaned_training_data,
    load_feature_batch,
    make_model_pipeline,
)
from .train import (
    champion_version,
    configure_mlflow,
    original_data_sha256,
    train_and_register_baseline,
)


def population_stability_index(
    reference: pd.Series,
    incoming: pd.Series,
    *,
    bins: int,
    epsilon: float = 1e-6,
) -> float:
    """Compute PSI using quantile bins learned only from the reference data."""
    reference_values = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    incoming_values = pd.to_numeric(incoming, errors="coerce").dropna().to_numpy()
    if len(reference_values) == 0 or len(incoming_values) == 0:
        raise ValueError("PSI needs at least one numeric value in both datasets")

    quantiles = np.linspace(0, 1, bins + 1)
    boundaries = np.unique(np.quantile(reference_values, quantiles))
    # -/+ infinity keep new values outside the training range in the edge bins.
    edges = np.concatenate(([-np.inf], boundaries[1:-1], [np.inf]))
    reference_share = np.histogram(reference_values, bins=edges)[0] / len(reference_values)
    incoming_share = np.histogram(incoming_values, bins=edges)[0] / len(incoming_values)
    reference_share = np.clip(reference_share, epsilon, None)
    incoming_share = np.clip(incoming_share, epsilon, None)
    return float(np.sum((incoming_share - reference_share) * np.log(incoming_share / reference_share)))


def categorical_total_variation(reference: pd.Series, incoming: pd.Series) -> float:
    """Measure categorical distribution movement with total variation distance."""
    reference_values = reference.astype("string").fillna("<missing>")
    incoming_values = incoming.astype("string").fillna("<missing>")
    levels = pd.Index(reference_values.unique()).union(pd.Index(incoming_values.unique()))
    reference_share = reference_values.value_counts(normalize=True).reindex(levels, fill_value=0)
    incoming_share = incoming_values.value_counts(normalize=True).reindex(levels, fill_value=0)
    return float(0.5 * np.abs(reference_share - incoming_share).sum())


def build_drift_report(
    reference: pd.DataFrame,
    incoming: pd.DataFrame,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every configured numeric and categorical feature for drift."""
    params = params or load_params()
    monitoring = params["monitoring"]
    numeric_threshold = float(monitoring["drift_threshold"])
    categorical_threshold = float(monitoring["categorical_drift_threshold"])

    numeric = {
        column: {
            "method": "psi_quantile_bins",
            "score": population_stability_index(
                reference[column], incoming[column], bins=int(monitoring["psi_bins"])
            ),
        }
        for column in params["features"]["numeric"]
    }
    for result in numeric.values():
        result["drifted"] = result["score"] >= numeric_threshold

    categorical = {
        column: {
            "method": "total_variation_distance",
            "score": categorical_total_variation(reference[column], incoming[column]),
        }
        for column in params["features"]["categorical"]
    }
    for result in categorical.values():
        result["drifted"] = result["score"] >= categorical_threshold

    drifted_features = [
        column
        for column, result in {**numeric, **categorical}.items()
        if result["drifted"]
    ]
    return {
        "reference": "cleaned_train.csv",
        "incoming": "later.csv",
        "reference_rows": int(len(reference)),
        "incoming_rows": int(len(incoming)),
        "thresholds": {
            "numeric_psi": numeric_threshold,
            "categorical_total_variation": categorical_threshold,
        },
        "numeric_features": numeric,
        "categorical_features": categorical,
        "drifted_features": drifted_features,
        "retraining_signal": bool(drifted_features),
        "interpretation": (
            "Drift starts an evaluation cycle; promotion still requires the configured "
            "holdout-period MAE improvement."
        ),
    }


def promotion_allowed(v1_mae: float, v2_mae: float, minimum_improvement: float) -> bool:
    """Require at least the client-specified relative MAE improvement."""
    return v2_mae <= v1_mae * (1 - minimum_improvement)


def _model_version(client: MlflowClient, model_name: str) -> ModelVersion:
    """Return the registered champion, bootstrapping v1 only when absent."""
    try:
        return client.get_model_version_by_alias(model_name, "champion")
    except MlflowException:
        train_and_register_baseline()
        return client.get_model_version_by_alias(model_name, "champion")


def _model_overrides_from_run(client: MlflowClient, run_id: str) -> dict[str, Any]:
    """Reuse v1's winning hyperparameters for a like-for-like v2 comparison."""
    logged = client.get_run(run_id).data.params
    max_depth = logged["max_depth"]
    return {
        "n_estimators": int(logged["n_estimators"]),
        "max_depth": None if max_depth == "None" else int(max_depth),
        "min_samples_leaf": int(logged.get("min_samples_leaf", 1)),
    }


def _write_yaml(relative_path: str, content: dict[str, Any]) -> None:
    destination = project_path(relative_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(content, stream, sort_keys=False, allow_unicode=True)


def _update_findings(
    *,
    params: dict[str, Any],
    baseline_version: ModelVersion,
    champion: ModelVersion,
    drift_report: dict[str, Any],
    mae_by_group: dict[str, float],
    v1_mae: float,
    v2_mae: float,
    decision: str,
) -> None:
    findings_path = project_path("reports/findings.yaml")
    with findings_path.open(encoding="utf-8") as stream:
        findings = yaml.safe_load(stream)

    monitoring = findings["monitoring"]
    monitoring["psi"] = {
        column: float(result["score"])
        for column, result in drift_report["numeric_features"].items()
    }
    monitoring["most_drifted_feature"] = max(
        monitoring["psi"], key=monitoring["psi"].get
    )
    monitoring["mae_by_group"] = {group: float(value) for group, value in mae_by_group.items()}
    monitoring["worst_served_group"] = max(mae_by_group, key=mae_by_group.get)
    monitoring["mae_v1_on_check"] = float(v1_mae)
    monitoring["mae_v2_on_check"] = float(v2_mae)
    monitoring["decision"] = decision

    tracking = findings["tracking"]
    tracking["experiment_name"] = params["mlflow"]["experiment_name"]
    tracking["best_run_id"] = baseline_version.run_id
    tracking["registered_model_name"] = params["mlflow"]["registered_model_name"]
    tracking["champion_version"] = str(champion.version)
    _write_yaml("reports/findings.yaml", findings)


def _write_holdout_predictions(model, params: dict[str, Any]) -> Path:
    holdout = load_feature_batch(params["data"]["holdout_features"])
    predictions = model.predict(feature_frame(holdout, params))
    output_path = project_path(params["artifacts"]["holdout_predictions"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"record_id": holdout["record_id"], "prediction": predictions.astype(float)}
    ).to_csv(output_path, index=False)
    return output_path


def run_monitoring(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run drift checks, safe retraining, and final holdout prediction export."""
    params = params or load_params()
    os.chdir(REPOSITORY_ROOT)
    client = configure_mlflow(params)
    model_name = params["mlflow"]["registered_model_name"]
    baseline_version = _model_version(client, model_name)
    v1_model = mlflow.sklearn.load_model(f"models:/{model_name}@champion")

    cleaned_train = load_cleaned_training_data(params, persist=True)
    later = load_feature_batch(params["data"]["raw_later"]).sort_values("date").reset_index(drop=True)
    drift_report = build_drift_report(cleaned_train, later, params)
    _write_yaml(params["artifacts"]["drift_report"], drift_report)

    target = params["target"]
    v1_later_prediction = v1_model.predict(feature_frame(later, params))
    mae_by_group = {
        str(group): float(mean_absolute_error(part[target], part["_prediction"]))
        for group, part in later.assign(_prediction=v1_later_prediction).groupby("shed", sort=True)
    }
    split_index = int(len(later) * float(params["monitoring"]["later_split_ratio"]))
    calibration = later.iloc[:split_index]
    check = later.iloc[split_index:]
    v1_check_mae = float(mean_absolute_error(check[target], v1_model.predict(feature_frame(check, params))))

    v2_training_data = pd.concat([cleaned_train, calibration], ignore_index=True)
    v2_model = make_model_pipeline(
        params,
        overrides=_model_overrides_from_run(client, baseline_version.run_id),
    )
    v2_model.fit(feature_frame(v2_training_data, params), v2_training_data[target])
    v2_check_mae = float(mean_absolute_error(check[target], v2_model.predict(feature_frame(check, params))))
    improvement_threshold = float(params["monitoring"]["promotion_improvement_threshold"])
    promoted = promotion_allowed(v1_check_mae, v2_check_mae, improvement_threshold)
    decision = "promote" if promoted else "keep"

    with mlflow.start_run(run_name="v2-retraining") as run:
        mlflow.log_params(
            {
                "data_sha256": original_data_sha256(params),
                "stage": "v2_retraining",
                "parent_champion_version": str(baseline_version.version),
                "calibration_rows": str(len(calibration)),
                "check_rows": str(len(check)),
                "promotion_improvement_threshold": str(improvement_threshold),
            }
        )
        mlflow.log_metrics(
            {
                "mae_v1_check": v1_check_mae,
                "mae_v2_check": v2_check_mae,
                "mae_improvement_fraction": (v1_check_mae - v2_check_mae) / v1_check_mae,
            }
        )
        mlflow.set_tag("promotion_decision", decision)
        mlflow.sklearn.log_model(v2_model, artifact_path="model")
        candidate_version = mlflow.register_model(f"runs:/{run.info.run_id}/model", model_name)
        if promoted:
            client.set_registered_model_alias(model_name, "champion", candidate_version.version)
        retraining_run_id = run.info.run_id

    champion = client.get_model_version_by_alias(model_name, "champion")
    if promoted:
        model_path = project_path(params["artifacts"]["production_model"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v2_model, model_path)

    champion_model = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
    prediction_path = _write_holdout_predictions(champion_model, params)
    retraining_report = {
        "baseline_version": str(baseline_version.version),
        "candidate_version": str(candidate_version.version),
        "champion_version": str(champion.version),
        "retraining_run_id": retraining_run_id,
        "v1_mae_on_check": v1_check_mae,
        "v2_mae_on_check": v2_check_mae,
        "required_relative_improvement": improvement_threshold,
        "actual_relative_improvement": (v1_check_mae - v2_check_mae) / v1_check_mae,
        "decision": decision,
        "reason": (
            "v2 met the required MAE improvement" if promoted else
            "v2 did not meet the required MAE improvement; the current champion was retained"
        ),
    }
    _write_yaml(params["artifacts"]["retraining_report"], retraining_report)
    _update_findings(
        params=params,
        baseline_version=baseline_version,
        champion=champion,
        drift_report=drift_report,
        mae_by_group=mae_by_group,
        v1_mae=v1_check_mae,
        v2_mae=v2_check_mae,
        decision=decision,
    )
    return {
        "drifted_features": drift_report["drifted_features"],
        "most_drifted_feature": max(
            drift_report["numeric_features"],
            key=lambda column: drift_report["numeric_features"][column]["score"],
        ),
        "worst_served_group": max(mae_by_group, key=mae_by_group.get),
        "v1_check_mae": v1_check_mae,
        "v2_check_mae": v2_check_mae,
        "decision": decision,
        "champion_version": str(champion.version),
        "prediction_path": str(prediction_path),
    }


def main() -> None:
    result = run_monitoring()
    print(
        f"Drifted features: {', '.join(result['drifted_features']) or 'none'}\n"
        f"Most drifted numeric feature: {result['most_drifted_feature']}\n"
        f"Worst served group: {result['worst_served_group']}\n"
        f"Check MAE — v1: {result['v1_check_mae']:.4f}, v2: {result['v2_check_mae']:.4f}\n"
        f"Decision: {result['decision']} (champion v{result['champion_version']})\n"
        f"Predictions: {result['prediction_path']}"
    )


if __name__ == "__main__":
    main()
