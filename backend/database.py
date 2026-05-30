"""
PneumoScan AI — Database Module
SQLite database setup for users and prediction history.
"""

import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "pneumoscan.db")


def get_db():
    """Get a database connection with row_factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            name      TEXT NOT NULL,
            email     TEXT UNIQUE NOT NULL,
            password  TEXT NOT NULL,
            created   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER REFERENCES users(id) ON DELETE CASCADE,
            label        TEXT NOT NULL,
            confidence   REAL NOT NULL,
            raw_score    REAL NOT NULL,
            threshold    REAL NOT NULL,
            image_path   TEXT,
            heatmap_path TEXT,
            created      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    conn.close()
    print("✅ Database initialized at", DB_PATH)


# ---------------------------------------------------------------------------
# User helpers
# ---------------------------------------------------------------------------

def create_user(name: str, email: str, hashed_pw: str) -> int:
    """Insert a new user. Returns the user id."""
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
        (name, email.lower().strip(), hashed_pw),
    )
    conn.commit()
    uid = cur.lastrowid
    conn.close()
    return uid


def get_user_by_email(email: str):
    """Fetch a user row by email."""
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM users WHERE email = ?", (email.lower().strip(),)
    ).fetchone()
    conn.close()
    return row


def get_user_by_id(uid: int):
    """Fetch a user row by id."""
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    conn.close()
    return row


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def save_prediction(user_id: int, label: str, confidence: float,
                    raw_score: float, threshold: float,
                    image_path: str = None, heatmap_path: str = None) -> int:
    """Save a prediction to the database. Returns the prediction id."""
    conn = get_db()
    cur = conn.execute(
        """INSERT INTO predictions
           (user_id, label, confidence, raw_score, threshold, image_path, heatmap_path)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (user_id, label, confidence, raw_score, threshold, image_path, heatmap_path),
    )
    conn.commit()
    pid = cur.lastrowid
    conn.close()
    return pid


def get_user_predictions(user_id: int, limit: int = 50):
    """Get predictions for a user, newest first."""
    conn = get_db()
    rows = conn.execute(
        """SELECT * FROM predictions WHERE user_id = ?
           ORDER BY created DESC LIMIT ?""",
        (user_id, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_prediction_by_id(pred_id: int):
    """Fetch a single prediction by its id."""
    conn = get_db()
    row = conn.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def delete_prediction(pred_id: int, user_id: int) -> bool:
    """Delete a prediction (only if it belongs to the user)."""
    conn = get_db()
    cur = conn.execute(
        "DELETE FROM predictions WHERE id = ? AND user_id = ?",
        (pred_id, user_id),
    )
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted
