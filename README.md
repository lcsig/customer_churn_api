# Customer Churn Prediction System

A production-ready customer churn prediction system built with Flask, Cassandra, and MLFlow. This system provides real-time churn predictions through a REST API, automated model retraining via cron scheduling, and a web-based dashboard for monitoring customer risk levels.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Installation](#installation)
- [Configuration](#configuration)
- [Docker Deployment](#docker-deployment)
- [API Reference](#api-reference)
- [Dashboard](#dashboard)
- [Simulation - Data Loading](#simulation---data-loading)
- [License](#license)

---

## Overview

This system predicts customer churn probability based on user event data (e.g., song plays, page visits, subscription changes). It supports multiple machine learning models (LightGBM, XGBoost, CatBoost, Random Forest) and provides:

- RESTful API with Swagger/OpenAPI documentation at `/docs`
- Real-time churn prediction for individual users
- Batch churn predictions with risk level classification (high/medium/low)
- Interactive web dashboard for visualizing churn risks
- Event ingestion endpoint for streaming user activity data
- Configurable feature sets for model training
- Support for multiple ML algorithms (LightGBM, XGBoost, CatBoost, Random Forest)
- Automated model retraining with cron scheduling
- Model caching for improved prediction latency
- Health check endpoints for monitoring
- Docker Compose deployment with service dependencies

---

## Architecture

![System Architecture](flow.svg)

<details>
<summary>ASCII Diagram (Text Version)</summary>

```
                                    +------------------+
                                    |     MLFlow       |
                                    |  Model Registry  |
                                    +--------+---------+
                                             |
+------------------+    +-------------------+|+-------------------+
|   Event Source   +--->|   Flask API       ||   Scheduler       |
|   (JSON/CSV)     |    |   (Port 8080)     ||   (Cron-based)    |
+------------------+    +--------+----------++---------+---------+
                                 |                     |
                        +--------v---------------------v---------+
                        |              Cassandra                 |
                        |           (Events Storage)             |
                        +----------------------------------------+
```

</details>

### Components

- **Flask API**: REST API with Swagger documentation for event ingestion, predictions, and administration
- **Cassandra**: NoSQL database for storing user event data with efficient time-series queries
- **MLFlow**: Model tracking, versioning, and registry for production model deployment
- **Scheduler**: Cron-based service for automated weekly model retraining

---

## Project Structure

```
.
├── app/                          # Main application directory
│   ├── api_models.py             # Flask-RESTX API response models
│   ├── app.py                    # Main Flask application and API endpoints
│   ├── config.py                 # Configuration loader with YAML support
│   ├── config.yaml               # Application configuration file
│   ├── config.yaml.bak           # Backup of configuration file
│   ├── cron/
│   │   └── retrain-cron          # Cron schedule for automated retraining
│   ├── db_manager.py             # Cassandra database manager
│   ├── Dockerfile                # Multi-stage Docker build configuration
│   ├── entrypoint.sh             # Docker entrypoint script
│   ├── requirements.txt          # Python dependencies for the app
│   ├── retrain_pipeline.py       # Model retraining pipeline
│   └── templates/
│       └── dashboard.html        # Web dashboard for churn visualization
├── docker-compose.yml            # Docker Compose service definitions
├── env.example                   # Example environment variables file
├── flow.svg                      # Architecture flow diagram
├── pyproject.toml                # Python project metadata and tool configs
├── requirements.txt              # Root-level Python dependencies
└── scripts/
    ├── load_data.py              # Data loading utility script
    └── sample_events.json        # Sample event data for testing
```

### Detailed File Descriptions

#### Root Directory

| File | Description |
|------|-------------|
| `docker-compose.yml` | Defines three services: Cassandra database, Flask API, and Scheduler. Includes health checks, volume mounts, and network configuration. Cassandra is configured with a 60-second start period before dependents start. |
| `env.example` | Template for environment variables. Contains MLFlow authentication credentials (`MLFLOW_USERNAME`, `MLFLOW_PASSWORD`). Copy to `.env` and fill in values. |
| `flow.svg` | SVG diagram illustrating the system architecture and data flow. |
| `pyproject.toml` | Python project configuration with metadata (name, version, description). Includes Ruff linter configuration targeting Python 3.10+ with 100-character line length. |
| `requirements.txt` | Root-level Python dependencies including Flask, Cassandra driver, MLFlow, pandas, scikit-learn, and the external churn library. |

#### Application Directory (`app/`)

| File | Description |
|------|-------------|
| `app.py` | Main Flask application. Defines all API endpoints organized into namespaces: health checks, event ingestion (`/v1/events/`), predictions (`/v1/predict/<user_id>`), and admin operations (`/v1/admin/`). Includes batch prediction generation for the dashboard and model caching logic (5-minute cache). |
| `api_models.py` | Flask-RESTX model definitions for API request/response schemas. Defines models for events, predictions, health status, errors, and configuration. Specifies required event fields: `userId`, `ts`, `sessionId`, `page`, `auth`, `level`, `itemInSession`. |
| `config.py` | Configuration loader that reads from `config.yaml`. Provides `get()` function with dot notation access (e.g., `config.get("api.port")`). Handles MLFlow URI construction with optional authentication from environment variables. |
| `config.yaml` | YAML configuration file with settings for: API (host, port), MLFlow (tracking URI, model name), Cassandra (hosts, port, keyspace), features (observation window, label window), model parameters for each algorithm, and prediction thresholds. |
| `db_manager.py` | Cassandra database manager class (`CassandraManager`). Handles connection management, schema initialization, event insertion, and various query methods for fetching events by user, time range, or up to a specific date. Includes `get_stats()` for basic statistics (total users/events). Creates the `events` table with `userId` as partition key and `ts` (timestamp) as clustering key. |
| `retrain_pipeline.py` | Model retraining pipeline. Fetches events from Cassandra, generates features using the configured feature set, trains the specified model type, and registers the model to MLFlow Model Registry. MLFlow experiment logging is disabled during training for simplicity—only the final model is registered. |
| `Dockerfile` | Multi-stage Docker build. Builder stage installs dependencies (includes git for pip install from GitHub). Final stage is based on Python 3.10-slim with cron and curl for scheduling and health checks. Exposes port 8080. |
| `entrypoint.sh` | Bash entrypoint script supporting three modes: `api` (runs Flask app), `scheduler` (starts cron daemon and tails log), `retrain` (runs retraining pipeline with arguments). |
| `requirements.txt` | App-specific Python dependencies (same as root). |

#### Cron Directory (`app/cron/`)

| File | Description |
|------|-------------|
| `retrain-cron` | Crontab configuration file. Schedules model retraining every Monday at midnight (`0 0 * * 1`). Runs `retrain_pipeline.py` and logs output to `/var/log/cron.log`. |

#### Templates Directory (`app/templates/`)

| File | Description |
|------|-------------|
| `dashboard.html` | Single-page web dashboard. Dark-themed UI built with vanilla JavaScript. Features: statistics cards showing user counts by risk level, filterable/searchable user table with churn probabilities, risk badges, and animated probability bars. Fetches basic stats from `/api/stats` first (works without model), then predictions from `/api/churn-predictions`. |

#### Scripts Directory (`scripts/`)

| File | Description |
|------|-------------|
| `load_data.py` | Python utility for loading event data into the system. Supports JSONL file format. Uses a thread pool (16 workers) for parallel event ingestion. Optionally triggers model retraining after data load. Usage: `python load_data.py <data_file> [api_url]` |
| `sample_events.json` | Sample JSON file with 5 example events demonstrating the expected event schema. Includes fields for user info, session data, page visits, and song plays. Useful for testing the system. |

---

## Dependencies

### External Library

This project imports a machine learning training library from an external GitHub repository:

```
churn_library @ git+https://github.com/lcsig/customer_churn.git@main
```

This library provides:
- Feature engineering classes (`FeatureSet1`, `FeatureSet2`)
- ML model wrappers (`LGBMModel`, `XGBoostModel`, `CatBoostModel`, `RandomForestModel`)
- MLFlow trainer (`MLFlowTrainer`)

The library is installed automatically when building the Docker image or installing requirements.

---

## Installation

### Prerequisites

- Python 3.10 or higher
- Docker and Docker Compose (for containerized deployment)
- Access to a Cassandra cluster
- Access to an MLFlow tracking server

### Local Development Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd customer_churn_api
```

2. Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure environment variables:

```bash
cp env.example .env
# Edit .env with your MLFlow credentials
```

5. Update configuration:

```bash
# Edit app/config.yaml with your settings
```

---

## Configuration

### Configuration File (`app/config.yaml`)

```yaml
# API Settings
api:
  host: "0.0.0.0"
  port: 8080
  debug: false

# MLFlow Settings
mlflow:
  tracking_uri: "http://your-mlflow-server:5000"
  model_name: "Production"

# Cassandra Settings
cassandra:
  hosts:
    - "cassandra"
  port: 9042
  keyspace: "churn_prediction"

# Feature Engineering
features:
  feature_set: "feature_set2"  # Options: feature_set1, feature_set2
  observation_window_days: 28
  label_window_days: 14

# Retraining Settings
retraining:
  model_type: "xgboost"  # Options: lgbm, xgboost, catboost, rf
  use_class_weights: true

# Model Hyperparameters
model_params:
  lgbm:
    n_estimators: 50
    learning_rate: 0.01
    max_depth: 3
    num_leaves: 7
    min_child_samples: 10

  xgboost:
    n_estimators: 100
    learning_rate: 0.01
    max_depth: 3
    min_child_weight: 2

  catboost:
    iterations: 50
    learning_rate: 0.01
    depth: 3

  rf:
    n_estimators: 50
    max_depth: 5
    min_samples_split: 10
    min_samples_leaf: 5

# Prediction Settings
prediction:
  default_threshold: 0.55
  risk_levels:
    high: 0.7
    medium: 0.4
```

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `MLFLOW_USERNAME` | MLFlow authentication username | No |
| `MLFLOW_PASSWORD` | MLFlow authentication password | No |

---

## Docker Deployment

### Quick Start

1. Create environment file:

```bash
cp env.example .env
# Edit .env with MLFlow credentials if needed
```

2. Update configuration:

```bash
# Edit app/config.yaml with your MLFlow tracking URI
```

3. Build and start services:

```bash
docker-compose up -d --build
```

4. Verify services are running:

```bash
docker-compose ps
```

### Services

| Service | Container Name | Port | Description |
|---------|---------------|------|-------------|
| cassandra | churn_cassandra | 9042 | Cassandra database |
| api | churn_api | 8080 | Flask API server |
| scheduler | churn_scheduler | - | Cron-based retraining scheduler |

---

## API Reference

The API documentation is available at `http://localhost:8080/docs` when the service is running.

### Endpoints Summary

#### Health

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health/check` | Comprehensive health check (database + MLFlow) |

#### Stats

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/stats` | Get basic database statistics (total users/events). Works without model. |

#### Events (v1)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/events/` | Ingest a user event |

#### Predictions (v1)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/v1/predict/<user_id>` | Get churn prediction for a user |

Query parameters:
- `days` (int): Observation window in days (default: 28)
- `threshold` (float): Classification threshold (default: 0.55)

#### Admin (v1)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/v1/admin/config` | Get current configuration |
| POST | `/v1/admin/reload-model` | Force reload model from MLFlow |
| POST | `/v1/admin/retrain` | Trigger model retraining (uses settings from config.yaml) |

### Example API Calls

#### Ingest an Event

```bash
curl -X POST http://localhost:8080/v1/events/ \
  -H "Content-Type: application/json" \
  -d '{
    "userId": "user_001",
    "ts": 1703577600000,
    "sessionId": 1001,
    "page": "NextSong",
    "auth": "Logged In",
    "level": "paid",
    "itemInSession": 1,
    "artist": "The Beatles",
    "song": "Hey Jude",
    "length": 431.0
  }'
```

#### Get Churn Prediction

```bash
curl http://localhost:8080/v1/predict/user_001?days=28&threshold=0.5
```

Response:

```json
{
  "success": true,
  "user_id": "user_001",
  "prediction": {
    "will_churn": false,
    "probability": 0.2341,
    "risk_level": "low",
    "threshold": 0.5
  },
  "metadata": {
    "events_count": 156,
    "features_count": 42,
    "observation_days": 28,
    "predicted_at": "2024-01-15T10:30:00"
  }
}
```

#### Health Check

```bash
curl http://localhost:8080/health/check
```

Response:

```json
{
  "success": true,
  "status": "healthy",
  "service": "churn-prediction-api",
  "version": "1.0.0",
  "timestamp": "2024-01-15T10:30:00",
  "components": {
    "database": {"healthy": true, "message": "connected"},
    "mlflow": {"healthy": true, "message": "model loaded"}
  }
}
```

---

## Dashboard

Access the web dashboard at `http://localhost:8080/` when the API is running.

### Features

- **Statistics Overview**: Total users, high/medium/low risk counts
- **User Table**: Sortable list of all users with churn predictions
- **Filtering**: Filter by risk level or "will churn" status
- **Search**: Search users by ID or name
- **Visual Indicators**: Color-coded risk badges and probability bars
- **Graceful Degradation**: Shows total user count even when model isn't loaded

### Screenshot

![Dashboard Screenshot](image.png)

*Dashboard showing churn predictions with statistics overview, risk level filtering, and user table with probability bars.*

### Screenshot Elements

- Dark-themed interface
- Real-time data from `/api/stats` and `/api/churn-predictions` endpoints
- Responsive design for mobile and desktop

---

## Simulation - Data Loading

Use the provided script to load event data:

```bash
# Load from JSONL file (one JSON object per line)
python scripts/load_data.py events.jsonl

# Specify custom API URL
python scripts/load_data.py events.jsonl http://api-server:8080

# Load only events up to a specific timestamp
python scripts/load_data.py events.jsonl --max-ts 1543622400000
```

The script uses 16 parallel workers for fast ingestion and shows progress every 1000 events.

### Event Schema

Required fields:

| Field | Type | Description |
|-------|------|-------------|
| userId | string | Unique user identifier |
| ts | integer | Event timestamp (milliseconds since epoch) |
| sessionId | integer | Session identifier |
| page | string | Page/action type (e.g., "NextSong", "Home", "Thumbs Down") |
| auth | string | Authentication status |
| level | string | Subscription level ("free" or "paid") |
| itemInSession | integer | Item position within session |

Optional fields:

| Field | Type | Description |
|-------|------|-------------|
| firstName | string | User's first name |
| lastName | string | User's last name |
| registration | integer | Registration timestamp |
| gender | string | User gender ("M" or "F") |
| artist | string | Artist name (for song plays) |
| song | string | Song name |
| length | float | Song length in seconds |
| location | string | User location |
| userAgent | string | Browser user agent |

---


## License

This project is proprietary software. All rights reserved.
