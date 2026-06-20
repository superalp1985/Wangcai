"""SQLite session storage for Wangcai."""

from __future__ import annotations

import sqlite3
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from app_paths import SESSION_DB_PATH, ensure_data_dirs


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class SessionRecord:
    id: str
    name: str
    created_at: str
    updated_at: str
    entry_count: int = 0


@dataclass
class EntryRecord:
    id: str
    session_id: str
    timestamp: str
    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    speaker_hint: str


@dataclass
class SessionTermRecord:
    session_id: str
    kind: str
    source: str
    target: str
    note: str = ""


class SessionStore:
    def __init__(self, db_path: str | Path = SESSION_DB_PATH):
        ensure_data_dirs()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_db = Path(__file__).resolve().parent / "wangcai_sessions.sqlite3"
        if self.db_path == SESSION_DB_PATH and legacy_db.exists() and not self.db_path.exists():
            shutil.copy2(legacy_db, self.db_path)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                deleted_at TEXT
            );

            CREATE TABLE IF NOT EXISTS entries (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                source_lang TEXT,
                target_lang TEXT,
                speaker_hint TEXT,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            );

            CREATE INDEX IF NOT EXISTS idx_entries_session_time
                ON entries(session_id, timestamp);

            CREATE TABLE IF NOT EXISTS session_terms (
                session_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                target TEXT,
                note TEXT,
                PRIMARY KEY(session_id, kind, source),
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            );
            """
        )
        self.conn.commit()

    def list_sessions(self) -> list[SessionRecord]:
        rows = self.conn.execute(
            """
            SELECT s.id, s.name, s.created_at, s.updated_at, COUNT(e.id) AS entry_count
            FROM sessions s
            LEFT JOIN entries e ON e.session_id = s.id
            WHERE s.deleted_at IS NULL
            GROUP BY s.id
            ORDER BY s.updated_at DESC
            """
        ).fetchall()
        return [SessionRecord(**dict(row)) for row in rows]

    def create_session(self, name: str | None = None) -> SessionRecord:
        session_id = str(uuid.uuid4())
        ts = now_iso()
        if not name:
            name = "会议 " + datetime.now().strftime("%Y-%m-%d %H:%M")
        self.conn.execute(
            "INSERT INTO sessions(id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, name, ts, ts),
        )
        self.conn.commit()
        return SessionRecord(session_id, name, ts, ts, 0)

    def rename_session(self, session_id: str, name: str) -> None:
        self.conn.execute(
            "UPDATE sessions SET name = ?, updated_at = ? WHERE id = ?",
            (name, now_iso(), session_id),
        )
        self.conn.commit()

    def delete_session(self, session_id: str) -> None:
        self.conn.execute(
            "UPDATE sessions SET deleted_at = ?, updated_at = ? WHERE id = ?",
            (now_iso(), now_iso(), session_id),
        )
        self.conn.commit()

    def add_entry(
        self,
        session_id: str,
        source_text: str,
        translated_text: str,
        source_lang: str,
        target_lang: str,
        speaker_hint: str = "",
    ) -> EntryRecord:
        entry = EntryRecord(
            id=str(uuid.uuid4()),
            session_id=session_id,
            timestamp=now_iso(),
            source_text=source_text,
            translated_text=translated_text,
            source_lang=source_lang,
            target_lang=target_lang,
            speaker_hint=speaker_hint,
        )
        self.conn.execute(
            """
            INSERT INTO entries(
                id, session_id, timestamp, source_text, translated_text,
                source_lang, target_lang, speaker_hint
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.id,
                entry.session_id,
                entry.timestamp,
                entry.source_text,
                entry.translated_text,
                entry.source_lang,
                entry.target_lang,
                entry.speaker_hint,
            ),
        )
        self.conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (entry.timestamp, session_id),
        )
        self.conn.commit()
        return entry

    def list_entries(self, session_id: str) -> list[EntryRecord]:
        rows = self.conn.execute(
            """
            SELECT id, session_id, timestamp, source_text, translated_text,
                   source_lang, target_lang, speaker_hint
            FROM entries
            WHERE session_id = ?
            ORDER BY timestamp ASC
            """,
            (session_id,),
        ).fetchall()
        return [EntryRecord(**dict(row)) for row in rows]

    def list_entries_page(self, session_id: str, limit: int = 80, before_timestamp: str | None = None) -> list[EntryRecord]:
        if before_timestamp:
            rows = self.conn.execute(
                """
                SELECT id, session_id, timestamp, source_text, translated_text,
                       source_lang, target_lang, speaker_hint
                FROM entries
                WHERE session_id = ? AND timestamp < ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (session_id, before_timestamp, int(limit)),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT id, session_id, timestamp, source_text, translated_text,
                       source_lang, target_lang, speaker_hint
                FROM entries
                WHERE session_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (session_id, int(limit)),
            ).fetchall()
        return [EntryRecord(**dict(row)) for row in reversed(rows)]

    def update_entry(
        self,
        entry_id: str,
        source_text: str | None = None,
        translated_text: str | None = None,
    ) -> None:
        updates = []
        params = []
        if source_text is not None:
            updates.append("source_text = ?")
            params.append(source_text)
        if translated_text is not None:
            updates.append("translated_text = ?")
            params.append(translated_text)
        if not updates:
            return
        params.append(entry_id)
        self.conn.execute(
            f"UPDATE entries SET {', '.join(updates)} WHERE id = ?",
            params,
        )
        self.conn.commit()

    def list_terms(self, session_id: str, kind: str) -> list[SessionTermRecord]:
        rows = self.conn.execute(
            """
            SELECT session_id, kind, source, COALESCE(target, '') AS target, COALESCE(note, '') AS note
            FROM session_terms
            WHERE session_id = ? AND kind = ?
            ORDER BY rowid ASC
            """,
            (session_id, kind),
        ).fetchall()
        return [SessionTermRecord(**dict(row)) for row in rows]

    def replace_terms(self, session_id: str, kind: str, terms: list[SessionTermRecord]) -> None:
        self.conn.execute(
            "DELETE FROM session_terms WHERE session_id = ? AND kind = ?",
            (session_id, kind),
        )
        for term in terms:
            source = (term.source or "").strip()
            if not source:
                continue
            self.conn.execute(
                """
                INSERT OR REPLACE INTO session_terms(session_id, kind, source, target, note)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    kind,
                    source,
                    (term.target or "").strip(),
                    (term.note or "").strip(),
                ),
            )
        self.conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (now_iso(), session_id),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
