import sqlite3
import logging
from datetime import datetime
from app.config import Config

logger = logging.getLogger(__name__)

class EventDatabase:
    def __init__(self, db_path: str = Config.DB_PATH):
        self.db_path = db_path
        self._init_tables()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_tables(self) -> None:
        """Creates tables for tracking processed emails and scraped events."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS seen_emails (
                        message_id TEXT PRIMARY KEY,
                        event_name TEXT,
                        processed_at TEXT
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS seen_events (
                        event_url TEXT PRIMARY KEY,
                        event_name TEXT,
                        discovered_at TEXT
                    )
                """)
            logger.info("SQLite database initialized successfully.")
        except Exception as e:
            logger.error(f"Database initialization error: {e}")
            raise

    def is_email_processed(self, message_id: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT 1 FROM seen_emails WHERE message_id = ?", (message_id,)
            )
            return cursor.fetchone() is not None

    def mark_email_processed(self, message_id: str, event_name: str | None = None) -> None:
        with self._get_connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO seen_emails (message_id, event_name, processed_at) VALUES (?, ?, ?)",
                (message_id, event_name or "Ignored/Non-Event", datetime.now().isoformat()),
            )
        logger.info(f"Saved email ID '{message_id}' to SQLite.")

    def is_event_seen(self, event_url: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT 1 FROM seen_events WHERE event_url = ?", (event_url,)
            )
            return cursor.fetchone() is not None

    def mark_event_seen(self, event_url: str, event_name: str) -> None:
        with self._get_connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO seen_events (event_url, event_name, discovered_at) VALUES (?, ?, ?)",
                (event_url, event_name, datetime.now().isoformat()),
            )

if __name__ == "__main__":
    db = EventDatabase()
    test_id = "msg_thub_001"
    print("Already processed?", db.is_email_processed(test_id))
    db.mark_email_processed(test_id, "T-Hub Global Summit")
    print("Already processed after saving?", db.is_email_processed(test_id))
