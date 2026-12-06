import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

DB_PATH = Path(__file__).parent / "chat_history.db"


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def init_db() -> None:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
        )
    """)
    conn.commit()
    conn.close()


def register_user(name: str, email: str, password: str) -> Dict[str, Any]:
    """Register a new user. Returns user dict or raises ValueError on duplicate email."""
    uid = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()
    pw_hash = _hash_password(password)
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (uid, name.strip(), email.strip().lower(), pw_hash, now),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise ValueError("Email already registered")
    conn.close()
    return {"id": uid, "name": name.strip(), "email": email.strip().lower(), "created_at": now}


def login_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    """Authenticate a user. Returns user dict on success, None on failure."""
    pw_hash = _hash_password(password)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, name, email, created_at FROM users WHERE email = ? AND password_hash = ?",
        (email.strip().lower(), pw_hash),
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def create_session(title: str = "New Consultation", session_id: Optional[str] = None) -> Dict[str, Any]:
    sid = session_id or str(uuid4())
    now = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR IGNORE INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (sid, title, now, now),
    )
    conn.commit()
    conn.close()
    return {"id": sid, "title": title, "created_at": now, "updated_at": now}


def get_all_sessions() -> List[Dict[str, Any]]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.id, s.title, s.created_at, s.updated_at,
               (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) as message_count,
               (SELECT m.content FROM messages m WHERE m.session_id = s.id ORDER BY m.created_at ASC LIMIT 1) as first_message
        FROM sessions s
        ORDER BY s.updated_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_session_messages(session_id: str) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, role, content, citations_json, created_at
        FROM messages
        WHERE session_id = ?
        ORDER BY created_at ASC
    """, (session_id,))
    rows = cursor.fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        try:
            item["citations"] = json.loads(item.get("citations_json") or "[]")
        except Exception:
            item["citations"] = []
        del item["citations_json"]
        results.append(item)
    return results


def save_message(
    session_id: str,
    role: str,
    content: str,
    citations: Optional[List[Dict[str, Any]]] = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    msg_id = str(uuid4())
    citations_str = json.dumps(citations or [])

    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()

    # Ensure session exists
    cursor.execute("SELECT title, (SELECT COUNT(*) FROM messages WHERE session_id = ?) FROM sessions WHERE id = ?", (session_id, session_id))
    row = cursor.fetchone()

    if not row:
        # Create session with title from first message
        title = content[:38] + ("..." if len(content) > 38 else "") if role == "user" else "New Consultation"
        cursor.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, title, now, now),
        )
    else:
        current_title, msg_count = row[0], row[1]
        # Auto-update session title if it's the default and user sent first message
        if role == "user" and (current_title == "New Consultation" or msg_count == 0):
            new_title = content[:38] + ("..." if len(content) > 38 else "")
            cursor.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?", (new_title, now, session_id))
        else:
            cursor.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))

    cursor.execute(
        "INSERT INTO messages (id, session_id, role, content, citations_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (msg_id, session_id, role, content, citations_str, now),
    )
    conn.commit()
    conn.close()


def delete_session(session_id: str) -> bool:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    cursor.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def update_session_title(session_id: str, new_title: str) -> bool:
    now = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?", (new_title, now, session_id))
    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()
    return updated


# Initialize on load
init_db()
