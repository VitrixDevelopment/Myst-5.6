"""Local SQLite storage. No telemetry, accounts, or cloud sync."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from threading import RLock


class Storage:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.database = self.directory / "myst.sqlite3"
        if os.name == "posix":
            self.directory.chmod(0o700)
            descriptor = os.open(self.database, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                os.fchmod(descriptor, 0o600)
            finally:
                os.close(descriptor)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL, updated REAL);
                CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, metrics TEXT, created REAL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS provider_state(id INTEGER PRIMARY KEY CHECK(id = 1), value TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, id);
            """)

    def connect(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def settings(self) -> dict:
        with self.lock, self.connect() as db:
            return {row["key"]: json.loads(row["value"]) for row in db.execute("SELECT * FROM settings")}

    def update_settings(self, values: dict) -> dict:
        with self.lock, self.connect() as db:
            for key, value in values.items():
                db.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                           (key, json.dumps(value)))
        return self.settings()

    def provider(self) -> dict:
        """Read provider configuration separately from ordinary UI settings.

        The API key lives in this separate row and is never included in the
        settings response returned to the browser.
        """

        with self.lock, self.connect() as db:
            row = db.execute("SELECT value FROM provider_state WHERE id=1").fetchone()
            return json.loads(row["value"]) if row else {}

    def update_provider(self, value: dict) -> dict:
        with self.lock, self.connect() as db:
            db.execute(
                "INSERT INTO provider_state(id,value) VALUES(1,?) "
                "ON CONFLICT(id) DO UPDATE SET value=excluded.value",
                (json.dumps(value),),
            )
        return self.provider()

    def list_conversations(self) -> list[dict]:
        with self.lock, self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM conversations ORDER BY updated DESC")]

    def create_conversation(self, title: str = "New chat") -> dict:
        identifier, now = str(uuid.uuid4()), time.time()
        with self.lock, self.connect() as db:
            db.execute("INSERT INTO conversations VALUES(?,?,?,?)", (identifier, title[:100], now, now))
        return {"id": identifier, "title": title[:100], "created": now, "updated": now}

    def get_conversation(self, identifier: str) -> dict | None:
        with self.lock, self.connect() as db:
            row = db.execute("SELECT * FROM conversations WHERE id=?", (identifier,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["messages"] = []
            for message in db.execute("SELECT id,role,content,metrics,created FROM messages WHERE conversation_id=? ORDER BY id", (identifier,)):
                item = dict(message)
                item["metrics"] = json.loads(item["metrics"]) if item["metrics"] else None
                result["messages"].append(item)
            return result

    def rename_conversation(self, identifier: str, title: str) -> bool:
        with self.lock, self.connect() as db:
            cursor = db.execute("UPDATE conversations SET title=?,updated=? WHERE id=?", (title[:100], time.time(), identifier))
            return cursor.rowcount > 0

    def delete_conversation(self, identifier: str) -> bool:
        with self.lock, self.connect() as db:
            cursor = db.execute("DELETE FROM conversations WHERE id=?", (identifier,))
            return cursor.rowcount > 0

    def add_message(self, conversation_id: str, role: str, content: str, metrics: dict | None = None) -> int:
        with self.lock, self.connect() as db:
            cursor = db.execute("INSERT INTO messages(conversation_id,role,content,metrics,created) VALUES(?,?,?,?,?)",
                                (conversation_id, role, content, json.dumps(metrics) if metrics else None, time.time()))
            db.execute("UPDATE conversations SET updated=? WHERE id=?", (time.time(), conversation_id))
            return int(cursor.lastrowid)
