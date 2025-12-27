#!/usr/bin/env python3
"""
Load event data into the Churn Prediction API.

Usage:
    python load_data.py <data_file> [api_url] [--max-ts <timestamp>]

Examples:
    python load_data.py events.jsonl
    python load_data.py events.jsonl http://localhost:8080
    uv run scripts/load_data.py ~/Desktop/8/data_clean_process/customer_churn_cleaned.json --max-ts 1542153600000
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API_URL = "http://localhost:8080"
EVENTS_ENDPOINT = "/v1/events/"
RETRAIN_ENDPOINT = "/v1/admin/retrain"

# Retry configuration
MAX_RETRIES = 5
BACKOFF_FACTOR = 0.5  # 0.5, 1, 2, 4, 8 seconds


def create_session() -> requests.Session:
    """Create a session with retry logic."""
    session = requests.Session()
    retry_strategy = Retry(
        total=MAX_RETRIES,
        backoff_factor=BACKOFF_FACTOR,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["POST", "GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_maxsize=20)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def load_jsonl(file_path: str) -> list:
    """Load events from JSONL file (one JSON object per line)."""
    events = []
    with open(file_path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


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
    parser = argparse.ArgumentParser(description="Load event data into the Churn Prediction API")
    parser.add_argument("data_file", help="Path to JSONL file containing events")
    parser.add_argument("api_url", nargs="?", default=API_URL, help="API base URL")
    parser.add_argument(
        "--max-ts", type=int, help="Maximum timestamp - only load events up to this point"
    )
    args = parser.parse_args()

    # Load events
    print(f"Loading {args.data_file}...")
    events = load_jsonl(args.data_file)
    print(f"Found {len(events)} events")

    # Filter by max timestamp if specified
    if args.max_ts:
        events = [e for e in events if e.get("ts", 0) <= args.max_ts]
        print(f"Filtered to {len(events)} events (ts <= {args.max_ts})")

    # Create session with retry logic
    session = create_session()

    # Send events using thread pool
    def send_event(event):
        for attempt in range(MAX_RETRIES):
            try:
                r = session.post(f"{args.api_url}{EVENTS_ENDPOINT}", json=event, timeout=30)
                return r.status_code == 201
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt < MAX_RETRIES - 1:
                    wait_time = BACKOFF_FACTOR * (2**attempt)
                    time.sleep(wait_time)
                else:
                    print(f"Error after {MAX_RETRIES} retries: {e}")
                    return False
            except Exception as e:
                print(f"Error: {e}")
                return False
        return False

    success, failed, completed = 0, 0, 0
    with ThreadPoolExecutor(max_workers=10) as executor:  # Reduced workers to avoid overwhelming
        futures = {executor.submit(send_event, event): event for event in events}
        for future in as_completed(futures):
            if future.result():
                success += 1
            else:
                failed += 1
            completed += 1
            if completed % 1000 == 0:
                print(f"Progress: {completed}/{len(events)}")

    print(f"\nDone! Success: {success}, Failed: {failed}")

    # Close session
    session.close()

    # Ask to retrain
    answer = input("\nTrigger model retraining? [y/N]: ").strip().lower()
    if answer == "y":
        trigger_retrain(args.api_url)


if __name__ == "__main__":
    main()
