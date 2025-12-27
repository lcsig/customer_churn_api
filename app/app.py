"""Flask API for Churn Prediction System with Swagger documentation."""

from datetime import datetime, timedelta
from http import HTTPStatus
from pathlib import Path

import config
import mlflow
import pandas as pd
from api_models import APIModels
from db_manager import CassandraManager, get_db
from flask import Flask, jsonify, render_template, request
from flask_restx import Api, Namespace, Resource
from ml_training.features.feature_set1 import FeatureSet1
from ml_training.features.feature_set2 import FeatureSet2

FEATURE_SETS = {
    "feature_set1": FeatureSet1,
    "feature_set2": FeatureSet2,
}


def get_feature_set_class():
    """Get the configured feature set class."""
    name = config.get("features.feature_set", "feature_set1")
    return FEATURE_SETS.get(name, FeatureSet1)


# --- Constants ---

API_VERSION = "1.0.0"
SERVICE_NAME = "churn-prediction-api"
MODEL_CACHE_SECONDS = 300

# --- App Setup ---

template_dir = Path(__file__).parent / "templates"
app = Flask(__name__, template_folder=str(template_dir))


# =============================================================================
# Dashboard Routes (must be defined BEFORE Flask-RESTX Api initialization)
# =============================================================================


@app.route("/")
def dashboard():
    """Serve the churn prediction dashboard UI."""
    return render_template("dashboard.html")


# --- Flask-RESTX API Setup ---

api = Api(
    app,
    version=API_VERSION,
    title="Churn Prediction API",
    description="Production API for customer churn prediction",
    doc="/docs",
)

# --- Register Models ---

models = APIModels(api)

# --- Create Namespaces ---

health_ns = Namespace("health", description="Health check operations")
v1_events_ns = Namespace("v1/events", description="Event ingestion operations")
v1_predict_ns = Namespace("v1/predict", description="Prediction operations")
v1_admin_ns = Namespace("v1/admin", description="Administrative operations")

api.add_namespace(health_ns)
api.add_namespace(v1_events_ns)
api.add_namespace(v1_predict_ns)
api.add_namespace(v1_admin_ns)

# --- Global State ---

_db: CassandraManager = None
_model = None
_model_loaded_at = None


def get_database() -> CassandraManager:
    """Get or create database connection."""
    global _db
    if _db is None:
        try:
            _db = get_db()
        except Exception as e:
            raise ConnectionError(f"Database connection failed: {e}")
    return _db


def load_model(force_reload=False):
    """Load production model from MLFlow with caching."""
    global _model, _model_loaded_at

    now = datetime.now()
    if not force_reload and _model is not None and _model_loaded_at:
        if (now - _model_loaded_at).seconds < MODEL_CACHE_SECONDS:
            return _model

    tracking_uri = config.get_mlflow_uri()
    model_name = config.get("mlflow.model_name", "Production")
    mlflow.set_tracking_uri(tracking_uri)

    # Get the latest version using MLflow's API
    try:
        client = mlflow.tracking.MlflowClient()
        latest_versions = client.get_latest_versions(model_name)
        if latest_versions:
            latest = latest_versions[0]
            # Use sklearn.load_model to get access to predict_proba()
            _model = mlflow.sklearn.load_model(f"models:/{model_name}/{latest.version}")
            _model_loaded_at = now
            return _model
    except Exception:
        pass

    return None


def check_database_health() -> tuple:
    """Check database connectivity."""
    try:
        db = get_database()
        db.session.execute("SELECT now() FROM system.local")
        return True, "connected"
    except Exception as e:
        return False, str(e)


def check_mlflow_health() -> tuple:
    """Check MLFlow connectivity."""
    try:
        model = load_model()
        if model:
            return True, "model loaded"
        return False, "model not available"
    except Exception as e:
        return False, str(e)


def create_feature_generator(db: CassandraManager, user_id: str = None, days: int = 30):
    """Create a feature generator using the configured feature set class."""
    FeatureSetClass = get_feature_set_class()

    class CassandraFeatureGenerator(FeatureSetClass):
        """Feature generator that reads from Cassandra."""

        def __init__(self):
            self.db = db
            self.user_id = user_id
            self.days = days
            self.df = None
            self.data_path = None

        def load_data(self):
            # Get Monday (use current day if already Monday, otherwise previous Monday)
            max_ts = self.db.get_max_timestamp()
            if max_ts:
                max_date = datetime.fromtimestamp(max_ts / 1000)
            else:
                max_date = datetime.now()

            if max_date.weekday() == 0:  # Already Monday
                end = max_date
            else:
                end = max_date - timedelta(days=max_date.weekday())
            end = end.replace(hour=0, minute=0, second=0, microsecond=0)

            if self.user_id:
                # For single user, fetch their events
                start = end - timedelta(days=self.days)
                events = self.db.fetch_events(self.user_id, self.days)
            else:
                start = end - timedelta(days=self.days)
                events = self.db.fetch_events_in_range(start, end)

            if not events:
                self.df = pd.DataFrame()
                return self

            self.df = pd.DataFrame(events)
            self.df["ts_dt"] = pd.to_datetime(self.df["ts"], unit="ms")
            self.df["registration_dt"] = pd.to_datetime(self.df["registration"], unit="ms")
            self.df = self.df.sort_values("ts_dt").reset_index(drop=True)
            return self

    return CassandraFeatureGenerator()


# =============================================================================
# Health Namespace
# =============================================================================


@health_ns.route("/check")
class HealthCheck(Resource):
    @health_ns.doc("health_check")
    @health_ns.response(HTTPStatus.OK, "Success", models.health)
    @health_ns.response(HTTPStatus.SERVICE_UNAVAILABLE, "Service Unavailable", models.error)
    def get(self):
        """Comprehensive health check endpoint."""
        try:
            db_ok, db_msg = check_database_health()
            ml_ok, ml_msg = check_mlflow_health()

            components = {
                "database": {"healthy": db_ok, "message": db_msg},
                "mlflow": {"healthy": ml_ok, "message": ml_msg},
            }

            all_healthy = db_ok and ml_ok
            status_code = HTTPStatus.OK if all_healthy else HTTPStatus.SERVICE_UNAVAILABLE

            return {
                "success": all_healthy,
                "status": "healthy" if all_healthy else "degraded",
                "service": SERVICE_NAME,
                "version": API_VERSION,
                "timestamp": datetime.now().isoformat(),
                "components": components,
            }, status_code

        except Exception as e:
            return {"success": False, "error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR


# =============================================================================
# Events Namespace (v1)
# =============================================================================


def validate_event(data: dict) -> tuple:
    """Validate required fields in event data. Returns (is_valid, error_message)."""
    if not data:
        return False, "No JSON data provided"

    missing = [f for f in models.REQUIRED_EVENT_FIELDS if f not in data or data[f] is None]
    if missing:
        return False, f"Missing required fields: {', '.join(missing)}"

    return True, None


@v1_events_ns.route("/")
class EventIngestion(Resource):
    @v1_events_ns.doc("create_event")
    @v1_events_ns.expect(models.event)
    @v1_events_ns.response(HTTPStatus.CREATED, "Event created", models.event_response)
    @v1_events_ns.response(HTTPStatus.BAD_REQUEST, "Invalid input", models.error)
    @v1_events_ns.response(HTTPStatus.SERVICE_UNAVAILABLE, "Database unavailable", models.error)
    def post(self):
        """Store a user event."""
        try:
            data = api.payload

            # Validate required fields
            is_valid, error = validate_event(data)
            if not is_valid:
                return {"success": False, "error": error}, HTTPStatus.BAD_REQUEST

            db = get_database()
            success = db.insert_event(data)

            if success:
                return {
                    "success": True,
                    "userId": data["userId"],
                    "ts": data["ts"],
                }, HTTPStatus.CREATED

            return {"success": False, "error": "Insert failed"}, HTTPStatus.INTERNAL_SERVER_ERROR

        except ConnectionError as e:
            return {"success": False, "error": str(e)}, HTTPStatus.SERVICE_UNAVAILABLE
        except Exception as e:
            return {"success": False, "error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR


# =============================================================================
# Predict Namespace (v1)
# =============================================================================


@v1_predict_ns.route("/<string:user_id>")
@v1_predict_ns.param("user_id", "The user identifier")
class ChurnPrediction(Resource):
    @v1_predict_ns.doc("predict_churn")
    @v1_predict_ns.param("days", "Observation window in days", type=int, default=28)
    @v1_predict_ns.param("threshold", "Classification threshold", type=float, default=0.5)
    @v1_predict_ns.response(HTTPStatus.OK, "Prediction successful", models.prediction_response)
    @v1_predict_ns.response(HTTPStatus.NOT_FOUND, "User not found", models.error)
    @v1_predict_ns.response(HTTPStatus.SERVICE_UNAVAILABLE, "Model not available", models.error)
    def get(self, user_id: str):
        """Generate churn prediction for a user."""
        try:
            days = request.args.get(
                "days", config.get("features.observation_window_days", 28), type=int
            )
            threshold = request.args.get(
                "threshold", config.get("prediction.default_threshold", 0.5), type=float
            )

            # Load model
            model = load_model()
            if not model:
                return {
                    "success": False,
                    "error": "Model not available. Ensure MLFlow is running.",
                }, HTTPStatus.SERVICE_UNAVAILABLE

            # Get user data
            db = get_database()
            gen = create_feature_generator(db, user_id, days)
            gen.load_data()

            if gen.df is None or gen.df.empty:
                return {
                    "success": False,
                    "error": f"No events found for user {user_id} in the last {days} days",
                }, HTTPStatus.NOT_FOUND

            # Get Monday cutoff date
            max_ts = db.get_max_timestamp()
            if max_ts:
                max_date = datetime.fromtimestamp(max_ts / 1000)
            else:
                max_date = datetime.now()
            if max_date.weekday() == 0:
                cutoff = max_date
            else:
                cutoff = max_date - timedelta(days=max_date.weekday())
            cutoff = cutoff.replace(hour=0, minute=0, second=0, microsecond=0)

            # Generate features
            features_df = gen.generate_features(
                cutoff_date=cutoff,
                observation_window_days=days,
                active_users_only=True,
            )

            if features_df.empty:
                return {
                    "success": False,
                    "error": "Feature generation failed",
                }, HTTPStatus.INTERNAL_SERVER_ERROR

            # Predict
            X = features_df.drop(columns=["userId"], errors="ignore").fillna(0)

            try:
                # Use predict_proba to get actual probability scores
                proba = model.predict_proba(X)
                churn_prob = float(proba[0, 1])  # Probability of class 1 (churn)
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Prediction failed: {str(e)}",
                }, HTTPStatus.INTERNAL_SERVER_ERROR

            # Determine risk level
            high = config.get("prediction.risk_levels.high", 0.7)
            medium = config.get("prediction.risk_levels.medium", 0.4)
            risk = "high" if churn_prob >= high else "medium" if churn_prob >= medium else "low"

            return {
                "success": True,
                "user_id": user_id,
                "prediction": {
                    "will_churn": churn_prob >= threshold,
                    "probability": round(churn_prob, 4),
                    "risk_level": risk,
                    "threshold": threshold,
                },
                "metadata": {
                    "events_count": len(gen.df),
                    "features_count": len(X.columns),
                    "observation_days": days,
                    "predicted_at": datetime.now().isoformat(),
                },
            }, HTTPStatus.OK

        except ConnectionError as e:
            return {"success": False, "error": str(e)}, HTTPStatus.SERVICE_UNAVAILABLE
        except Exception as e:
            return {"success": False, "error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR


# =============================================================================
# Admin Namespace (v1)
# =============================================================================


@v1_admin_ns.route("/config")
class Configuration(Resource):
    @v1_admin_ns.doc("get_config")
    @v1_admin_ns.response(HTTPStatus.OK, "Success", models.config_response)
    def get(self):
        """Return current configuration."""
        return {
            "api": {"host": config.get("api.host"), "port": config.get("api.port")},
            "mlflow": {
                "tracking_uri": config.get("mlflow.tracking_uri"),
                "model_name": config.get("mlflow.model_name"),
            },
            "cassandra": {
                "hosts": config.get("cassandra.hosts"),
                "keyspace": config.get("cassandra.keyspace"),
            },
            "features": {"observation_window_days": config.get("features.observation_window_days")},
            "prediction": {"default_threshold": config.get("prediction.default_threshold")},
        }, HTTPStatus.OK


@v1_admin_ns.route("/reload-model")
class ReloadModel(Resource):
    @v1_admin_ns.doc("reload_model")
    @v1_admin_ns.response(HTTPStatus.OK, "Model reloaded", models.success)
    @v1_admin_ns.response(HTTPStatus.SERVICE_UNAVAILABLE, "Model reload failed", models.error)
    def post(self):
        """Force reload the ML model from MLFlow."""
        try:
            model = load_model(force_reload=True)
            if model:
                return {"success": True, "message": "Model reloaded"}, HTTPStatus.OK
            return {
                "success": False,
                "error": "Model not available",
            }, HTTPStatus.SERVICE_UNAVAILABLE
        except Exception as e:
            return {"success": False, "error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR


@v1_admin_ns.route("/retrain")
class RetrainModel(Resource):
    @v1_admin_ns.doc("retrain_model")
    @v1_admin_ns.response(HTTPStatus.OK, "Retraining completed", models.success)
    @v1_admin_ns.response(HTTPStatus.INTERNAL_SERVER_ERROR, "Retraining failed", models.error)
    def post(self):
        """Trigger model retraining, register to MLflow, and reload."""
        try:
            from retrain_pipeline import run_retraining

            # Run retraining (all settings loaded from config.yaml)
            result = run_retraining()

            if result and result.get("success"):
                # Force reload the newly trained model
                model = load_model(force_reload=True)
                if model:
                    return {
                        "success": True,
                        "message": "Model retrained and loaded",
                        "run_id": result.get("run_id"),
                        "model_type": result.get("model_type"),
                    }, HTTPStatus.OK
                else:
                    return {
                        "success": True,
                        "message": "Model trained but reload failed",
                        "run_id": result.get("run_id"),
                    }, HTTPStatus.OK
            else:
                return {
                    "success": False,
                    "error": "Retraining failed - check logs for details",
                }, HTTPStatus.INTERNAL_SERVER_ERROR

        except Exception as e:
            return {"success": False, "error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR


# =============================================================================
# Churn Dashboard UI and Batch Predictions
# =============================================================================


def get_monday_cutoff() -> datetime:
    """
    Get the Monday cutoff date for predictions.
    Uses Monday of current week if data exists up to now,
    otherwise uses Monday of the week containing the max timestamp.
    """
    try:
        db = get_database()
        max_ts = db.get_max_timestamp()

        if max_ts:
            max_date = datetime.fromtimestamp(max_ts / 1000)
            now = datetime.now()

            # If max data is before today, use Monday of that week
            if max_date.date() < now.date():
                reference_date = max_date
            else:
                reference_date = now
        else:
            reference_date = datetime.now()

        # Calculate Monday of that week (weekday() returns 0 for Monday)
        days_since_monday = reference_date.weekday()
        monday = reference_date - timedelta(days=days_since_monday)
        # Set to start of day
        return monday.replace(hour=0, minute=0, second=0, microsecond=0)

    except Exception:
        # Fallback to Monday of current week
        now = datetime.now()
        days_since_monday = now.weekday()
        monday = now - timedelta(days=days_since_monday)
        return monday.replace(hour=0, minute=0, second=0, microsecond=0)


def create_batch_feature_generator(events_df: pd.DataFrame):
    """Create a batch feature generator using the configured feature set class."""
    FeatureSetClass = get_feature_set_class()

    class BatchFeatureGenerator(FeatureSetClass):
        """Feature generator for batch predictions from Cassandra data."""

        def __init__(self):
            self.df = events_df
            self.data_path = None

        def load_data(self):
            """Data is already loaded via constructor."""
            return self

    return BatchFeatureGenerator()


def generate_batch_predictions() -> dict:
    """
    Generate churn predictions for all users.
    Uses data up to Monday of current week (or max data date).
    """
    # Get the cutoff date (Monday)
    cutoff_date = get_monday_cutoff()
    observation_days = config.get("features.observation_window_days", 28)
    threshold = config.get("prediction.default_threshold", 0.5)
    high_risk_threshold = config.get("prediction.risk_levels.high", 0.7)
    medium_risk_threshold = config.get("prediction.risk_levels.medium", 0.4)

    # Load model
    model = load_model()
    if not model:
        return {
            "success": False,
            "error": "Model not available. Ensure MLFlow is running and a model is registered.",
        }

    # Fetch events
    try:
        db = get_database()
        events = db.fetch_events_up_to(cutoff_date, lookback_days=observation_days)

        if not events:
            return {
                "success": False,
                "error": f"No events found up to {cutoff_date.isoformat()}",
            }

        # Create DataFrame
        df = pd.DataFrame(events)
        df["ts_dt"] = pd.to_datetime(df["ts"], unit="ms")
        df["registration_dt"] = pd.to_datetime(df["registration"], unit="ms")
        df = df.sort_values("ts_dt").reset_index(drop=True)

        # Generate features for all users
        gen = create_batch_feature_generator(df)
        features_df = gen.generate_features(
            cutoff_date=cutoff_date,
            observation_window_days=observation_days,
            active_users_only=True,
        )

        if features_df.empty:
            return {
                "success": False,
                "error": "Feature generation produced no data",
            }

        # Get user IDs before dropping
        user_ids = features_df["userId"].tolist() if "userId" in features_df.columns else []

        # Prepare features for prediction
        X = features_df.drop(columns=["userId"], errors="ignore").fillna(0)

        # Generate predictions
        try:
            # Use predict_proba to get actual probability scores
            proba = model.predict_proba(X)
            churn_probs = proba[:, 1]  # Probability of class 1 (churn)
        except Exception as e:
            return {
                "success": False,
                "error": f"Prediction failed: {str(e)}",
            }

        # Build user info mapping from events
        user_info = {}
        for _, row in df.drop_duplicates(subset=["userId"]).iterrows():
            uid = row["userId"]
            first_name = row.get("firstName", "") or ""
            last_name = row.get("lastName", "") or ""
            name = f"{first_name} {last_name}".strip()
            user_info[uid] = {
                "name": name,
                "events_count": len(df[df["userId"] == uid]),
            }

        # Build predictions list
        predictions = []
        stats = {
            "total_users": len(user_ids),
            "high_risk": 0,
            "medium_risk": 0,
            "low_risk": 0,
            "will_churn": 0,
        }

        for i, user_id in enumerate(user_ids):
            prob = float(churn_probs[i])
            will_churn = prob >= threshold

            if prob >= high_risk_threshold:
                risk_level = "high"
                stats["high_risk"] += 1
            elif prob >= medium_risk_threshold:
                risk_level = "medium"
                stats["medium_risk"] += 1
            else:
                risk_level = "low"
                stats["low_risk"] += 1

            if will_churn:
                stats["will_churn"] += 1

            info = user_info.get(user_id, {})
            predictions.append(
                {
                    "user_id": user_id,
                    "probability": round(prob, 4),
                    "will_churn": will_churn,
                    "risk_level": risk_level,
                    "name": info.get("name", ""),
                    "events_count": info.get("events_count", 0),
                }
            )

        return {
            "success": True,
            "cutoff_date": cutoff_date.isoformat(),
            "threshold": threshold,
            "observation_days": observation_days,
            "predictions": predictions,
            "statistics": stats,
            "generated_at": datetime.now().isoformat(),
        }

    except ConnectionError as e:
        return {"success": False, "error": f"Database connection failed: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.route("/api/stats")
def api_stats():
    """API endpoint for basic database stats (works without model)."""
    try:
        db = get_database()
        stats = db.get_stats()

        # Calculate cutoff date from max timestamp
        cutoff_date = None
        if stats.get("max_timestamp"):
            max_date = datetime.fromtimestamp(stats["max_timestamp"] / 1000)
            days_since_monday = max_date.weekday()
            monday = max_date - timedelta(days=days_since_monday)
            cutoff_date = monday.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

        return jsonify(
            {
                "success": True,
                "total_users": stats["total_users"],
                "total_events": stats["total_events"],
                "cutoff_date": cutoff_date,
            }
        ), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/churn-predictions")
def api_churn_predictions():
    """API endpoint for batch churn predictions."""
    result = generate_batch_predictions()
    status_code = 200 if result.get("success") else 500
    return jsonify(result), status_code


# =============================================================================
# Main
# =============================================================================


if __name__ == "__main__":
    try:
        get_database().init_schema()
        print("Database initialized")
    except Exception as e:
        print(f"DB init warning: {e}")

    port = config.get("api.port", 8080)
    debug = config.get("api.debug", False)
    print(f"Starting {SERVICE_NAME} v{API_VERSION} on port {port}")
    print(f"Swagger docs: http://localhost:{port}/docs")
    app.run(host="0.0.0.0", port=port, debug=debug)
