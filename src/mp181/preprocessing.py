"""Shared data preparation and model construction for MP181.

The training and monitoring flows deliberately use this module so that a
retrained model sees exactly the same usable features as the initial model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import load_params, project_path


def _normalise_fabric(values: pd.Series) -> pd.Series:
    """Map the known raw spelling variants to the three approved categories."""
    cleaned = values.astype("string").str.strip().str.lower()
    return cleaned.replace(
        {
            "cot.": "cotton",
            "sil.": "silk",
            "pol.": "polyester",
        }
    )


def normalise_feature_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply feature-safe normalisation to any incoming batch.

    This does not change row count or apply the Shed 1 unit correction: later
    and holdout data already use years, whereas only the original training
    file contains the months-versus-years issue.
    """
    result = frame.copy()
    if "fabric" in result:
        result["fabric"] = _normalise_fabric(result["fabric"])
    return result


def clean_training_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented corrections to the original, messy train file."""
    result = normalise_feature_values(frame)
    result = result.drop_duplicates().reset_index(drop=True)
    shed_1 = result["shed"].eq("Shed 1")
    result.loc[shed_1, "loom_age_yr"] = result.loc[shed_1, "loom_age_yr"] / 12
    return result


def load_cleaned_training_data(params: dict[str, Any] | None = None, *, persist: bool = True) -> pd.DataFrame:
    """Read, clean, and optionally materialise the reproducible training set."""
    params = params or load_params()
    raw = pd.read_csv(project_path(params["data"]["raw_train"]))
    cleaned = clean_training_data(raw)
    if persist:
        destination = project_path(params["data"]["cleaned_train"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(destination, index=False)
    return cleaned


def load_feature_batch(relative_path: str) -> pd.DataFrame:
    """Load a clean incoming batch while preserving its records and row count."""
    return normalise_feature_values(pd.read_csv(project_path(relative_path)))


def feature_columns(params: dict[str, Any] | None = None) -> list[str]:
    """Return model inputs in their configured order."""
    params = params or load_params()
    features = params["features"]
    return [*features["numeric"], *features["categorical"]]


def feature_frame(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Validate and return only model inputs, excluding IDs, dates, and leakage."""
    columns = feature_columns(params)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return frame.loc[:, columns].copy()


def make_model_pipeline(
    params: dict[str, Any] | None = None,
    *,
    overrides: dict[str, Any] | None = None,
) -> Pipeline:
    """Create the deterministic preprocessing-plus-regression pipeline."""
    params = params or load_params()
    model_config = {**params["model"], **(overrides or {})}
    numeric = params["features"]["numeric"]
    categorical = params["features"]["categorical"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    estimator = RandomForestRegressor(
        n_estimators=int(model_config["n_estimators"]),
        max_depth=model_config["max_depth"],
        min_samples_leaf=int(model_config.get("min_samples_leaf", 1)),
        random_state=int(model_config["random_state"]),
        n_jobs=1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])
