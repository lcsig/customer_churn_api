#!/usr/bin/env python3
"""
Load event data into the Churn Prediction API.

Usage:
    python load_data.py <data_file> [api_url]

Examples:
    python load_data.py events.json
    python load_data.py events.csv http://localhost:8080
"""

import csv
import json
import sys

import requests

API_URL = "http://localhost:8080"
EVENTS_ENDPOINT = "/v1/events/"
RETRAIN_ENDPOINT = "/v1/admin/retrain"


def load_file(file_path: str) -> list:
    """Load events from JSON or CSV file."""
    if file_path.endswith(".json"):
        with open(file_path) as f:
            data = json.load(f)
            return data if isinstance(data, list) else data.get("events", [])

    elif file_path.endswith(".csv"):
        events = []
        with open(file_path) as f:
            for row in csv.DictReader(f):
                event = {}
                for k, v in row.items():
                    if v == "":
                        continue
                    if k in ("ts", "sessionId", "status", "itemInSession", "registration"):
                        event[k] = int(v)
                    elif k == "length":
                        event[k] = float(v)
                    else:
                        event[k] = v
                events.append(event)
        return events

    else:
        raise ValueError("File must be .json or .csv")


def trigger_retrain(api_url: str):
    """Trigger model retraining via API."""
    print("\nTriggering retraining...")
    try:
        r = requests.post(f"{api_url}{RETRAIN_ENDPOINT}", timeout=300)
        if r.status_code == 200:
            data = r.json()
            print(f"Retraining complete! Run ID: {data.get('run_id')}")
        else:
            print(f"Retraining failed: {r.text}")
    except Exception as e:
        print(f"Error: {e}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python load_data.py <data_file> [api_url]")
        sys.exit(1)

    file_path = sys.argv[1]
    api_url = sys.argv[2] if len(sys.argv) > 2 else API_URL

    # Load events
    print(f"Loading {file_path}...")
    events = load_file(file_path)
    print(f"Found {len(events)} events")

    # Send events
    success, failed = 0, 0
    for i, event in enumerate(events):
        try:
            r = requests.post(f"{api_url}{EVENTS_ENDPOINT}", json=event, timeout=10)
            if r.status_code == 201:
                success += 1
            else:
                failed += 1
        except Exception as e:
            failed += 1
            print(f"Error: {e}")

        if (i + 1) % 100 == 0:
            print(f"Progress: {i + 1}/{len(events)}")

    print(f"\nDone! Success: {success}, Failed: {failed}")

    # Ask to retrain
    answer = input("\nTrigger model retraining? [y/N]: ").strip().lower()
    if answer == "y":
        trigger_retrain(api_url)


if __name__ == "__main__":
    main()
