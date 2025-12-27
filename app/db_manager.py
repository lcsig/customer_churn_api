"""Cassandra Database Manager for Churn Prediction System."""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import config
from cassandra.cluster import Cluster
from cassandra.query import SimpleStatement


class CassandraManager:
    """Manages Cassandra database operations for event storage and retrieval."""

    def __init__(self, hosts=None, port=None, keyspace=None):
        self.hosts = hosts or config.get("cassandra.hosts", ["localhost"])
        self.port = port or config.get("cassandra.port", 9042)
        self.keyspace = keyspace or config.get("cassandra.keyspace", "churn_prediction")
        self.cluster = None
        self.session = None

    def connect(self):
        """Connect to Cassandra cluster."""
        self.cluster = Cluster(self.hosts, port=self.port)
        self.session = self.cluster.connect()
        print(f"Connected to Cassandra at {self.hosts}")
        return self

    def close(self):
        """Close connection."""
        if self.session:
            self.session.shutdown()
        if self.cluster:
            self.cluster.shutdown()

    def init_schema(self):
        """Create keyspace and tables if they don't exist."""
        self.session.execute(f"""
            CREATE KEYSPACE IF NOT EXISTS {self.keyspace}
            WITH replication = {{'class': 'SimpleStrategy', 'replication_factor': 1}}
        """)
        self.session.set_keyspace(self.keyspace)

        # Create events table
        # Partition key: userId (efficient per-user queries)
        # Clustering key: ts (timestamp) for time-ordered retrieval
        self.session.execute("""
            CREATE TABLE IF NOT EXISTS events (
                userId TEXT,
                ts BIGINT,
                sessionId BIGINT,
                page TEXT,
                auth TEXT,
                method TEXT,
                status INT,
                level TEXT,
                itemInSession INT,
                location TEXT,
                userAgent TEXT,
                lastName TEXT,
                firstName TEXT,
                registration BIGINT,
                gender TEXT,
                artist TEXT,
                song TEXT,
                length DOUBLE,
                PRIMARY KEY (userId, ts)
            ) WITH CLUSTERING ORDER BY (ts DESC)
        """)
        print("Events table created or already exists")

        # Create a secondary index for fetching bulk data by time range
        # This is useful for retraining pipelines
        try:
            self.session.execute("""
                CREATE INDEX IF NOT EXISTS events_ts_idx ON events (ts)
            """)
            print("Secondary index on 'ts' created or already exists")
        except Exception as e:
            # Some Cassandra versions may not support this syntax
            print(f"Note: Could not create secondary index: {e}")

        print("Schema initialization complete")
        return self

    def insert_event(self, event: Dict[str, Any]) -> bool:
        """Insert a single event. Returns True on success."""
        self.session.set_keyspace(self.keyspace)

        columns = {
            "userId": str,
            "ts": int,
            "sessionId": int,
            "page": str,
            "auth": str,
            "method": str,
            "status": int,
            "level": str,
            "itemInSession": int,
            "location": str,
            "userAgent": str,
            "lastName": str,
            "firstName": str,
            "registration": int,
            "gender": str,
            "artist": str,
            "song": str,
            "length": float,
        }

        cols, vals = [], []
        for col, cast in columns.items():
            if col in event and event[col] is not None:
                cols.append(col)
                try:
                    vals.append(cast(event[col]))
                except (ValueError, TypeError):
                    vals.append(event[col])

        if "userId" not in cols or "ts" not in cols:
            return False

        query = f"INSERT INTO events ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})"
        try:
            self.session.execute(query, vals)
            return True
        except Exception as e:
            print(f"Insert error: {e}")
            return False

    def fetch_events(self, user_id: str, days: int = None, limit: int = None) -> List[Dict]:
        """Fetch events for a user within the last N days."""
        days = days or config.get("features.observation_window_days", 30)
        self.session.set_keyspace(self.keyspace)

        cutoff_ts = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
        query = "SELECT * FROM events WHERE userId = %s AND ts >= %s"
        if limit:
            query += f" LIMIT {limit}"

        try:
            rows = self.session.execute(query, (user_id, cutoff_ts))
            return [self._row_to_dict(row) for row in rows]
        except Exception as e:
            print(f"Fetch error: {e}")
            return []

    def fetch_events_in_range(self, start: datetime, end: datetime) -> List[Dict]:
        """Fetch all events in date range (for retraining)."""
        self.session.set_keyspace(self.keyspace)

        start_ts = int(start.timestamp() * 1000)
        end_ts = int(end.timestamp() * 1000)

        query = SimpleStatement(
            "SELECT * FROM events WHERE ts >= %s AND ts < %s ALLOW FILTERING", fetch_size=1000
        )
        try:
            rows = self.session.execute(query, (start_ts, end_ts))
            return [self._row_to_dict(row) for row in rows]
        except Exception as e:
            print(f"Fetch error: {e}")
            return []

    def _row_to_dict(self, row) -> Dict:
        """Convert Cassandra row to dict."""
        return {
            "userId": row.userid,
            "ts": row.ts,
            "sessionId": row.sessionid,
            "page": row.page,
            "auth": row.auth,
            "method": row.method,
            "status": row.status,
            "level": row.level,
            "itemInSession": row.iteminsession,
            "location": row.location,
            "userAgent": row.useragent,
            "lastName": row.lastname,
            "firstName": row.firstname,
            "registration": row.registration,
            "gender": row.gender,
            "artist": row.artist,
            "song": row.song,
            "length": row.length,
        }

    def get_max_timestamp(self) -> Optional[int]:
        """Get the maximum timestamp in the events table."""
        self.session.set_keyspace(self.keyspace)
        try:
            rows = self.session.execute("SELECT MAX(ts) as max_ts FROM events")
            row = rows.one()
            return row.max_ts if row and row.max_ts else None
        except Exception as e:
            print(f"Error getting max timestamp: {e}")
            return None

    def get_stats(self) -> Dict[str, Any]:
        """Get basic statistics about the data (total users, total events)."""
        self.session.set_keyspace(self.keyspace)
        try:
            # Get unique user count and total events
            rows = self.session.execute("SELECT COUNT(*) as total_events FROM events")
            total_events = rows.one().total_events or 0

            # Get distinct users (requires scanning but works)
            user_rows = self.session.execute("SELECT DISTINCT userId FROM events")
            total_users = sum(1 for _ in user_rows)

            # Get max timestamp for date info
            max_ts = self.get_max_timestamp()

            return {
                "total_users": total_users,
                "total_events": total_events,
                "max_timestamp": max_ts,
            }
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {"total_users": 0, "total_events": 0, "max_timestamp": None}

    def fetch_events_up_to(self, end: datetime, lookback_days: int = 30) -> List[Dict]:
        """Fetch all events up to a specific date (for batch prediction)."""
        self.session.set_keyspace(self.keyspace)

        start = end - timedelta(days=lookback_days)
        start_ts = int(start.timestamp() * 1000)
        end_ts = int(end.timestamp() * 1000)

        query = SimpleStatement(
            "SELECT * FROM events WHERE ts >= %s AND ts < %s ALLOW FILTERING", fetch_size=1000
        )
        try:
            rows = self.session.execute(query, (start_ts, end_ts))
            return [self._row_to_dict(row) for row in rows]
        except Exception as e:
            print(f"Fetch error: {e}")
            return []


def get_db(hosts=None, port=None, keyspace=None) -> CassandraManager:
    """Create and connect a CassandraManager."""
    return CassandraManager(hosts, port, keyspace).connect()
