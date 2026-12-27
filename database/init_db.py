import os
from pathlib import Path

# SQLCipher use karne ki koshish karega; agar installed nahi hai to normal sqlite3 chalega
try:
    from sqlcipher3 import dbapi2 as sqlite3
    USING_SQLCIPHER = True
except ImportError:
    import sqlite3
    USING_SQLCIPHER = False

# Paths set karna
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "forensic_cases.db"
SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"

# Encryption key (Batch 4 mein isko OS Keyring mein shift karenge)
DB_KEY = os.environ.get("FORENSIC_DB_KEY", "dev-local-secret-key-change-later")


def init_database():
    # Ensure 'data' folder exists
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()

    if USING_SQLCIPHER:
        cursor.execute(f"PRAGMA key = '{DB_KEY}';")
        print("[OK] SQLCipher encryption enabled.")
    else:
        print("[INFO] Standard SQLite mode (SQLCipher not installed yet).")

    # schema.sql read karke run karna
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema_sql = f.read()

    cursor.executescript(schema_sql)
    conn.commit()

    # Verify karna ki saare tables ban gaye
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
    tables = [row[0] for row in cursor.fetchall()]

    print(f"\nDatabase successfully created at: {DB_PATH}")
    print(f"Total tables created ({len(tables)}):")
    for t in tables:
        print(f"  - {t}")

    conn.close()


if __name__ == "__main__":
    init_database()
