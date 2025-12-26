"""Configuration loader for Churn Prediction System."""

import os
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import yaml

# Load config from YAML
_config_path = Path(__file__).parent / "config.yaml"
with open(_config_path) as f:
    _config = yaml.safe_load(f)


def get(key: str, default=None):
    """Get config value using dot notation (e.g., 'api.port')."""
    keys = key.split(".")
    value = _config
    for k in keys:
        if isinstance(value, dict) and k in value:
            value = value[k]
        else:
            return default
    return value


def get_mlflow_uri() -> str:
    """
    Get MLFlow tracking URI with authentication if credentials are provided.
    Credentials come from environment variables (secrets).
    """
    base_uri = get("mlflow.tracking_uri", "http://localhost:5000")
    username = os.environ.get("MLFLOW_USERNAME", "")
    password = os.environ.get("MLFLOW_PASSWORD", "")

    if username and password:
        parsed = urlparse(base_uri)
        netloc = f"{username}:{password}@{parsed.hostname}"
        if parsed.port:
            netloc += f":{parsed.port}"
        return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))

    return base_uri
