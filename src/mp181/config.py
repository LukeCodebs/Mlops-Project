"""Configuration and repository-path helpers for the MP181 pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def load_params() -> dict[str, Any]:
    """Load the single project configuration file."""
    with (REPOSITORY_ROOT / "params.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def project_path(relative_path: str) -> Path:
    """Return an absolute path for a project-relative configuration value."""
    return REPOSITORY_ROOT / relative_path
