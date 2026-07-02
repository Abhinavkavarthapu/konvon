# create_db.py
# Sets up users.db with the users table + the 3 sample customers from the brief.
# Safe to re-run, it'll just overwrite the same rows.

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "users.db"

SAMPLE_USERS = [
    (101, "Riya Sharma", "Gold"),
    (102, "Aman Verma", "Silver"),
    (103, "Neha Iyer", "Platinum"),
]


def create_and_seed_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            membership_tier TEXT NOT NULL
        );
    """)

    cursor.executemany(
        "INSERT OR REPLACE INTO users (user_id, name, membership_tier) VALUES (?, ?, ?);",
        SAMPLE_USERS,
    )
    conn.commit()

    print(f"users.db ready at {DB_PATH}")
    for row in cursor.execute("SELECT user_id, name, membership_tier FROM users;"):
        print(" ", row)

    conn.close()


if __name__ == "__main__":
    create_and_seed_db()
