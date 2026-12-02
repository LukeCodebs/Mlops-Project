"""Train and register the initial MP181 champion model (v1)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from .config import REPOSITORY_ROOT, load_params, project_path
from .preprocessing import feature_frame, load_cleaned_training_data, make_model_pipeline


def configure_mlflow(params: dict[str, Any]) -> MlflowClient:
    """Point MLflow at the repository-local SQLite tracking database."""
    configured_uri = params["mlflow"]["tracking_uri"]
    if configured_uri == "sqlite:///mlflow.db":
        configured_uri = f"sqlite:///{REPOSITORY_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(configured_uri)
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    return MlflowClient()


def original_data_sha256(params: dict[str, Any]) -> str:
    """Hash the immutable raw training file required for MLflow traceability."""
    source = project_path(params["data"]["raw_train"])
    return hashlib.sha256(source.read_bytes()).hexdigest()


def champion_version(client: MlflowClient, model_name: str) -> str | None:
    """Return the champion version, or ``None`` before the first registration."""
    try:
        return client.get_model_version_by_alias(model_name, "champion").version
    except MlflowException:
        return None


def _log_candidate(
    *,
    candidate: dict[str, Any],
    train_x,
    train_y,
    validation_x,
    validation_y,
    data_sha256: str,
    params: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    pipeline = make_model_pipeline(params, overrides=candidate)
    pipeline.fit(train_x, train_y)
    mae = float(mean_absolute_error(validation_y, pipeline.predict(validation_x)))
    run_params = {
        "data_sha256": data_sha256,
        "stage": "v1_candidate_selection",
        "candidate": candidate["name"],
        "n_estimators": candidate["n_estimators"],
        "max_depth": candidate["max_depth"],
        "min_samples_leaf": candidate.get("min_samples_leaf", 1),
    }
    with mlflow.start_run(run_name=f"v1-candidate-{candidate['name']}"):
        mlflow.log_params({key: str(value) for key, value in run_params.items()})
        mlflow.log_metric("mae_validation", mae)
        mlflow.set_tag("model_role", "candidate")
    return mae, candidate


def train_and_register_baseline(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Select a v1 model, register it, and align the API artifact with it.

    The operation refuses to overwrite an existing champion. Monitoring owns
    promotion decisions after this initial baseline has been established.
    """
    params = params or load_params()
    os.chdir(REPOSITORY_ROOT)
    client = configure_mlflow(params)
    model_name = params["mlflow"]["registered_model_name"]
    existing_version = champion_version(client, model_name)
    if existing_version is not None:
        raise RuntimeError(
            f"A champion already exists as {model_name} version {existing_version}; "
            "use the monitoring pipeline for controlled retraining."
        )

    cleaned = load_cleaned_training_data(params, persist=True)
    target = params["target"]
    x_train, x_validation, y_train, y_validation = train_test_split(
        feature_frame(cleaned, params),
        cleaned[target],
        test_size=float(params["training"]["validation_ratio"]),
        random_state=int(params["model"]["random_state"]),
    )
    data_sha256 = original_data_sha256(params)
    scored_candidates = [
        _log_candidate(
            candidate=candidate,
            train_x=x_train,
            train_y=y_train,
            validation_x=x_validation,
            validation_y=y_validation,
            data_sha256=data_sha256,
            params=params,
        )
        for candidate in params["model"]["candidates"]
    ]
    validation_mae, winning_candidate = min(scored_candidates, key=lambda item: item[0])

    champion = make_model_pipeline(params, overrides=winning_candidate)
    champion.fit(feature_frame(cleaned, params), cleaned[target])
    with mlflow.start_run(run_name="v1-champion") as run:
        mlflow.log_params(
            {
                "data_sha256": data_sha256,
                "stage": "v1_initial_training",
                "selected_candidate": winning_candidate["name"],
                "n_estimators": str(winning_candidate["n_estimators"]),
                "max_depth": str(winning_candidate["max_depth"]),
                "min_samples_leaf": str(winning_candidate.get("min_samples_leaf", 1)),
                "training_rows": str(len(cleaned)),
            }
        )
        mlflow.log_metric("mae_validation", validation_mae)
        mlflow.sklearn.log_model(champion, artifact_path="model")
        mlflow.set_tag("model_role", "champion")
        registered = mlflow.register_model(f"runs:/{run.info.run_id}/model", model_name)
        client.set_registered_model_alias(model_name, "champion", registered.version)
        run_id = run.info.run_id

    model_path = project_path(params["artifacts"]["production_model"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, model_path)
    return {
        "run_id": run_id,
        "version": registered.version,
        "validation_mae": validation_mae,
        "candidate": winning_candidate["name"],
    }


def main() -> None:
    result = train_and_register_baseline()
    print(
        "Registered v1 champion "
        f"(version {result['version']}, validation MAE {result['validation_mae']:.4f}, "
        f"candidate {result['candidate']})."
    )


if __name__ == "__main__":
    main()
