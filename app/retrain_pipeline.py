"""Retraining Pipeline for Churn Prediction System."""

import argparse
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


def run_retraining(
    model_type: str = None,
    params: Optional[Dict] = None,
    observation_days: int = None,
    label_days: int = None,
    experiment_name: str = None,
    register: bool = True,
) -> Optional[Dict]:
    """Run the retraining pipeline."""
    model_type = model_type or config.get("retraining.model_type", "lgbm")
    observation_days = observation_days or config.get("features.observation_window_days", 28)
    label_days = label_days or config.get("features.label_window_days", 14)

    if model_type not in MODEL_CLASSES:
        return None

    model_class = MODEL_CLASSES[model_type]
    params = params or config.get(f"model_params.{model_type}", {})

    try:
        db = get_db()
    except Exception:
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
        experiment_name = (
            experiment_name or f"churn_retrain_{model_type}_{end_date.strftime('%Y%m%d')}"
        )
        trainer = MLFlowTrainer(
            feature_generator=feature_gen,
            model_class=model_class,
            tracking_uri=config.get_mlflow_uri(),
            experiment_name=experiment_name,
            observation_window_days=observation_days,
            label_window_days=label_days,
            use_class_weights=config.get("retraining.use_class_weights", True),
            enable_mlflow=True,
        )

        trainer.split_users(feature_gen.df["userId"].unique().tolist())
        model = trainer.train_final_model(params=params, final_cutoff_date=cutoff)

        if model is None:
            return None

        mlflow.set_tracking_uri(config.get_mlflow_uri())
        mlflow.set_experiment(experiment_name)
        registry_name = config.get("mlflow.model_name", "Production")

        with mlflow.start_run(run_name=f"final_{model_type}") as run:
            mlflow.log_params({"model_type": model_type, "cutoff": str(cutoff.date()), **params})
            mlflow.sklearn.log_model(
                model.model,
                "model",
                registered_model_name=registry_name if register else None,
            )
            run_id = run.info.run_id

        return {"success": True, "run_id": run_id, "model_type": model_type}

    except Exception:
        return None
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="Retrain churn prediction model")
    parser.add_argument("--model", choices=list(MODEL_CLASSES.keys()), help="Model type")
    parser.add_argument("--observation-days", type=int, help="Feature window days")
    parser.add_argument("--label-days", type=int, help="Label window days")
    parser.add_argument("--experiment", help="MLFlow experiment name")
    parser.add_argument("--no-register", action="store_true", help="Skip model registry")
    args = parser.parse_args()

    result = run_retraining(
        model_type=args.model,
        observation_days=args.observation_days,
        label_days=args.label_days,
        experiment_name=args.experiment,
        register=not args.no_register,
    )

    exit(0 if result else 1)


if __name__ == "__main__":
    main()
