"""Retraining Pipeline for Churn Prediction System."""

import logging
from datetime import datetime, timedelta
from typing import Dict, Optional

import config
import mlflow
import pandas as pd
from db_manager import CassandraManager, get_db
from ml_training.features.feature_set1 import FeatureSet1
from ml_training.features.feature_set2 import FeatureSet2
from ml_training.mlflow_trainer import MLFlowTrainer
from ml_training.models import CatBoostModel, LGBMModel, RandomForestModel, XGBoostModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    "lgbm": LGBMModel,
    "xgboost": XGBoostModel,
    "catboost": CatBoostModel,
    "rf": RandomForestModel,
}

FEATURE_SETS = {
    "feature_set1": FeatureSet1,
    "feature_set2": FeatureSet2,
}


def get_feature_set_class():
    """Get the configured feature set class."""
    name = config.get("features.feature_set", "feature_set1")
    return FEATURE_SETS.get(name, FeatureSet1)


def create_feature_generator(db: CassandraManager, start: datetime, end: datetime):
    """Create a feature generator using the configured feature set class."""
    FeatureSetClass = get_feature_set_class()

    class CassandraFeatureGenerator(FeatureSetClass):
        """Feature generator that reads from Cassandra."""

        def __init__(self):
            self.db = db
            self.start = start
            self.end = end
            self.df = None
            self.data_path = None

        def load_data(self):
            events = self.db.fetch_events_in_range(self.start, self.end)
            if not events:
                self.df = pd.DataFrame()
                return self

            self.df = pd.DataFrame(events)
            self.df["ts_dt"] = pd.to_datetime(self.df["ts"], unit="ms")
            self.df["registration_dt"] = pd.to_datetime(self.df["registration"], unit="ms")
            self.df = self.df.sort_values("ts_dt").reset_index(drop=True)
            return self

    return CassandraFeatureGenerator()


def run_retraining() -> Optional[Dict]:
    """Run the retraining pipeline. All settings loaded from config.yaml."""
    model_type = config.get("retraining.model_type", "lgbm")
    observation_days = config.get("features.observation_window_days", 28)
    label_days = config.get("features.label_window_days", 14)

    if model_type not in MODEL_CLASSES:
        return None

    model_class = MODEL_CLASSES[model_type]
    params = config.get(f"model_params.{model_type}", {})

    try:
        db = get_db()
    except Exception as e:
        logger.exception(f"Failed to connect to database: {e}")
        return None

    try:
        max_ts = db.get_max_timestamp()
        if not max_ts:
            return None

        # Get Monday (use current day if already Monday, otherwise previous Monday)
        max_date = datetime.fromtimestamp(max_ts / 1000)
        if max_date.weekday() == 0:  # Already Monday
            end_date = max_date
        else:
            end_date = max_date - timedelta(days=max_date.weekday())
        end_date = end_date.replace(hour=0, minute=0, second=0, microsecond=0)

        start = end_date - timedelta(days=observation_days + label_days)

        feature_gen = create_feature_generator(db, start, end_date)
        feature_gen.load_data()

        if feature_gen.df is None or feature_gen.df.empty:
            return None

        # Cutoff is the boundary between observation window and label window
        # Features look back observation_days from cutoff
        # Labels look forward label_days from cutoff
        cutoff = end_date - timedelta(days=label_days)
        trainer = MLFlowTrainer(
            feature_generator=feature_gen,
            model_class=model_class,
            observation_window_days=observation_days,
            label_window_days=label_days,
            use_class_weights=config.get("retraining.use_class_weights", True),
            enable_mlflow=False,
            test_size=0.0,
        )

        trainer.split_users(feature_gen.df["userId"].unique().tolist())
        model = trainer.train_final_model(params=params, final_cutoff_date=cutoff)

        if model is None:
            return None

        # Register model to MLflow Model Registry
        mlflow.set_tracking_uri(config.get_mlflow_uri())
        registry_name = config.get("mlflow.model_name", "Production")

        # Ensure we use an experiment
        mlflow.set_experiment("churn_production")

        model_info = mlflow.sklearn.log_model(
            model.model,
            artifact_path="model",
            registered_model_name=registry_name,
        )

        return {"success": True, "run_id": model_info.run_id, "model_type": model_type}

    except Exception as e:
        logger.exception(f"Retraining failed: {e}")
        return None
    finally:
        db.close()


def main():
    """Run retraining pipeline with settings from config.yaml."""
    result = run_retraining()
    exit(0 if result else 1)


if __name__ == "__main__":
    main()
