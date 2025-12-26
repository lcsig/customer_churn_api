"""API Response Models for Churn Prediction Service."""

from flask_restx import fields


class APIModels:
    """Container for all API response models."""

    def __init__(self, api):
        self.api = api
        self._register_models()

    def _register_models(self):
        """Register all models with the API."""

        # --- Common Models ---

        self.error = self.api.model(
            "Error",
            {
                "success": fields.Boolean(default=False, description="Always false for errors"),
                "error": fields.String(description="Error message"),
                "code": fields.String(description="Error code"),
            },
        )

        self.success = self.api.model(
            "Success",
            {
                "success": fields.Boolean(default=True, description="Operation success"),
                "message": fields.String(description="Success message"),
            },
        )

        # --- Health Models ---

        self.component_health = self.api.model(
            "ComponentHealth",
            {
                "healthy": fields.Boolean(description="Component health status"),
                "message": fields.String(description="Status message"),
            },
        )

        self.health = self.api.model(
            "Health",
            {
                "success": fields.Boolean(description="Overall health status"),
                "status": fields.String(description="Service status: healthy, degraded, unhealthy"),
                "service": fields.String(description="Service name"),
                "version": fields.String(description="API version"),
                "timestamp": fields.String(description="Current timestamp (ISO format)"),
                "components": fields.Raw(description="Component health status"),
            },
        )

        # --- Event Models ---

        # Required fields for event ingestion
        self.REQUIRED_EVENT_FIELDS = [
            "userId",
            "ts",
            "sessionId",
            "page",
            "auth",
            "level",
            "itemInSession",
        ]

        self.event = self.api.model(
            "Event",
            {
                # Required fields
                "userId": fields.String(required=True, description="User ID"),
                "ts": fields.Integer(required=True, description="Timestamp in milliseconds"),
                "sessionId": fields.Integer(required=True, description="Session ID"),
                "page": fields.String(required=True, description="Page visited"),
                "auth": fields.String(required=True, description="Auth status"),
                "level": fields.String(required=True, description="Subscription level (free/paid)"),
                "itemInSession": fields.Integer(
                    required=True, description="Item position in session"
                ),
                # Fields based on the event type
                "method": fields.String(description="HTTP method"),
                "status": fields.Integer(description="HTTP status code"),
                "location": fields.String(description="User location"),
                "userAgent": fields.String(description="User agent string"),
                "lastName": fields.String(description="User last name"),
                "firstName": fields.String(description="User first name"),
                "registration": fields.Integer(description="Registration timestamp"),
                "gender": fields.String(description="User gender (M/F)"),
                "artist": fields.String(description="Artist name"),
                "song": fields.String(description="Song name"),
                "length": fields.Float(description="Song length in seconds"),
            },
        )

        self.event_response = self.api.model(
            "EventResponse",
            {
                "success": fields.Boolean(description="Operation success"),
                "userId": fields.String(description="User ID"),
                "ts": fields.Integer(description="Event timestamp"),
            },
        )

        self.user_events_response = self.api.model(
            "UserEventsResponse",
            {
                "success": fields.Boolean(description="Operation success"),
                "user_id": fields.String(description="User ID"),
                "count": fields.Integer(description="Number of events returned"),
                "events": fields.List(fields.Raw, description="List of events"),
            },
        )

        # --- Prediction Models ---

        self.prediction = self.api.model(
            "Prediction",
            {
                "will_churn": fields.Boolean(description="Churn prediction result"),
                "probability": fields.Float(description="Churn probability (0-1)"),
                "risk_level": fields.String(description="Risk level: low, medium, high"),
                "threshold": fields.Float(description="Classification threshold used"),
            },
        )

        self.prediction_metadata = self.api.model(
            "PredictionMetadata",
            {
                "events_count": fields.Integer(description="Number of events analyzed"),
                "features_count": fields.Integer(description="Number of features generated"),
                "observation_days": fields.Integer(description="Observation window in days"),
                "predicted_at": fields.String(description="Prediction timestamp"),
            },
        )

        self.prediction_response = self.api.model(
            "PredictionResponse",
            {
                "success": fields.Boolean(description="Operation success"),
                "user_id": fields.String(description="User ID"),
                "prediction": fields.Nested(self.prediction),
                "metadata": fields.Nested(self.prediction_metadata),
            },
        )

        # --- Config Models ---

        self.api_config = self.api.model(
            "APIConfig",
            {
                "host": fields.String(description="API host"),
                "port": fields.Integer(description="API port"),
            },
        )

        self.mlflow_config = self.api.model(
            "MLFlowConfig",
            {
                "tracking_uri": fields.String(description="MLFlow tracking URI"),
                "model_name": fields.String(description="Model name in registry"),
            },
        )

        self.cassandra_config = self.api.model(
            "CassandraConfig",
            {
                "hosts": fields.List(fields.String, description="Cassandra hosts"),
                "keyspace": fields.String(description="Cassandra keyspace"),
            },
        )

        self.config_response = self.api.model(
            "ConfigResponse",
            {
                "api": fields.Nested(self.api_config),
                "mlflow": fields.Nested(self.mlflow_config),
                "cassandra": fields.Nested(self.cassandra_config),
                "features": fields.Raw(description="Feature configuration"),
                "prediction": fields.Raw(description="Prediction configuration"),
            },
        )
