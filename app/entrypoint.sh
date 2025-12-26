#!/bin/bash
set -e

case "$1" in
    api)
        echo "Starting Churn Prediction API..."
        exec python app.py
        ;;
    scheduler)
        echo "Starting cron scheduler..."
        echo "Configured schedule:"
        cat /etc/cron.d/retrain-cron

        # Export environment variables for cron jobs
        printenv | grep -v "no_proxy" >> /etc/environment

        # Start cron and tail the log
        cron
        exec tail -f /var/log/cron.log
        ;;
    retrain)
        echo "Running retraining pipeline..."
        shift  # Remove 'retrain' from args
        exec python retrain_pipeline.py "$@"
        ;;
    *)
        # Allow running arbitrary commands
        exec "$@"
        ;;
esac
