"""SQLite persistence layer for auth, datasets, predictions, campaigns, and SQL Studio."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt
import pandas as pd

from src.data_generator import ensure_sample_csv, generate_monthly_churn_trend

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "cis_studio.db"
SAMPLE_CSV_PATH = DATA_DIR / "sample_customers.csv"

DEMO_EMAIL = "demo@cisstudio.ai"
DEMO_PASSWORD = "Demo@2026"
DEMO_NAME = "Alex Rivera"


def get_connection(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row factory enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def init_db(db_path: str | Path = DB_PATH) -> None:
    """Initialize all database tables and seed demo user + sample dataset."""
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            company TEXT DEFAULT 'CustomerIQ Workspace',
            role TEXT DEFAULT 'Lead Analyst',
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS datasets_meta (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_name TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            uploaded_by TEXT NOT NULL,
            uploaded_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS campaigns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            segment TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            channel TEXT NOT NULL,
            target_accounts INTEGER NOT NULL,
            arr_protected REAL NOT NULL,
            status TEXT DEFAULT 'Draft',
            playbook TEXT NOT NULL,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS activity_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT,
            created_at TEXT NOT NULL
        )
        """
    )

    # Seed demo user if missing
    cur.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(?)", (DEMO_EMAIL,))
    if cur.fetchone() is None:
        pw_hash = bcrypt.hashpw(DEMO_PASSWORD.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        cur.execute(
            """
            INSERT INTO users (email, full_name, company, role, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (DEMO_EMAIL, DEMO_NAME, "CustomerIQ Demo Corp", "VP Customer Intelligence", pw_hash, _utc_now_iso()),
        )

    conn.commit()

    # Check if customers table exists and has data
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='customers'")
    has_customers = cur.fetchone() is not None
    if has_customers:
        cur.execute("SELECT COUNT(*) FROM customers")
        has_customers = cur.fetchone()[0] > 0

    conn.close()

    if not has_customers:
        sample_df = ensure_sample_csv(SAMPLE_CSV_PATH, n_accounts=285)
        save_customers_df(
            sample_df,
            dataset_name="Sample B2B SaaS Portfolio (285 accounts)",
            uploaded_by="system@cisstudio.ai",
            db_path=db_path,
        )
        seed_sample_campaigns(db_path=db_path)


def save_customers_df(
    df: pd.DataFrame,
    dataset_name: str,
    uploaded_by: str,
    db_path: str | Path = DB_PATH,
) -> None:
    """Persist customer dataset and corresponding monthly metrics to SQLite."""
    conn = get_connection(db_path)
    df.to_sql("customers", conn, if_exists="replace", index=False)

    # Update trend series baseline from actual dataset churn rate
    churn_rate = float(df["churned"].mean() * 100) if "churned" in df.columns else 12.8
    trend_df = generate_monthly_churn_trend(base_churn_pct=max(6.5, min(22.0, churn_rate)))
    trend_df.to_sql("monthly_metrics", conn, if_exists="replace", index=False)

    conn.execute(
        """
        INSERT INTO datasets_meta (dataset_name, row_count, uploaded_by, uploaded_at)
        VALUES (?, ?, ?, ?)
        """,
        (dataset_name, int(len(df)), uploaded_by, _utc_now_iso()),
    )
    conn.execute(
        "INSERT INTO activity_logs (user_email, action, details, created_at) VALUES (?, ?, ?, ?)",
        (uploaded_by, "DATASET_LOADED", f"{dataset_name} ({len(df)} rows)", _utc_now_iso()),
    )
    conn.commit()
    conn.close()


def save_predictions_df(pred_df: pd.DataFrame, db_path: str | Path = DB_PATH) -> None:
    """Persist scored churn predictions & segments table so SQL Studio can query it."""
    cols = [
        c for c in [
            "account_id", "account_name", "segment", "tier", "arr",
            "health_score", "nps_score", "seat_utilization_pct",
            "churn_probability", "confidence_score", "risk_level",
            "predicted_segment", "arr_at_risk", "top_driver",
        ]
        if c in pred_df.columns
    ]
    conn = get_connection(db_path)
    pred_df[cols].to_sql("predictions", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()


def load_customers_df(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Load the active customer dataset from SQLite."""
    conn = get_connection(db_path)
    df = pd.read_sql_query("SELECT * FROM customers", conn)
    conn.close()
    return df


def load_monthly_metrics(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Load monthly churn probability actuals & forecast from SQLite."""
    conn = get_connection(db_path)
    df = pd.read_sql_query("SELECT * FROM monthly_metrics ORDER BY month_order, series", conn)
    conn.close()
    return df


def get_active_dataset_meta(db_path: str | Path = DB_PATH) -> dict[str, Any]:
    """Return metadata for the most recently loaded dataset."""
    conn = get_connection(db_path)
    row = conn.execute("SELECT * FROM datasets_meta ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    return dict(row) if row else {
        "dataset_name": "Sample B2B SaaS Portfolio",
        "row_count": 0,
        "uploaded_by": "system",
        "uploaded_at": "",
    }


def seed_sample_campaigns(db_path: str | Path = DB_PATH) -> None:
    """Insert a few starter retention campaigns so the workspace feels alive."""
    conn = get_connection(db_path)
    count = conn.execute("SELECT COUNT(*) FROM campaigns").fetchone()[0]
    if count == 0:
        starter = [
            (
                "Q4 Enterprise Exec Alignment",
                "Enterprise",
                "High",
                "Executive Outreach",
                14,
                1420000.0,
                "Active",
                "Schedule VP-level QBR + seat adoption workshop",
                DEMO_EMAIL,
                _utc_now_iso(),
            ),
            (
                "Mid-Market Adoption Accelerator",
                "Mid-Market",
                "Medium",
                "In-App + Email",
                27,
                685000.0,
                "Scheduled",
                "Trigger guided feature checklist & CSM office hours",
                DEMO_EMAIL,
                _utc_now_iso(),
            ),
            (
                "SMB Renewal Fast-Track",
                "SMB",
                "High",
                "Automated Email",
                21,
                298000.0,
                "Draft",
                "Share ROI snapshot with flexible annual renewal offer",
                DEMO_EMAIL,
                _utc_now_iso(),
            ),
        ]
        conn.executemany(
            """
            INSERT INTO campaigns
            (name, segment, risk_level, channel, target_accounts, arr_protected, status, playbook, created_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            starter,
        )
        conn.commit()
    conn.close()


def create_campaign(
    name: str,
    segment: str,
    risk_level: str,
    channel: str,
    target_accounts: int,
    arr_protected: float,
    playbook: str,
    created_by: str,
    status: str = "Active",
    db_path: str | Path = DB_PATH,
) -> int:
    """Save a new retention campaign to SQLite."""
    conn = get_connection(db_path)
    cur = conn.execute(
        """
        INSERT INTO campaigns
        (name, segment, risk_level, channel, target_accounts, arr_protected, status, playbook, created_by, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (name, segment, risk_level, channel, int(target_accounts), float(arr_protected), status, playbook, created_by, _utc_now_iso()),
    )
    campaign_id = int(cur.lastrowid)
    conn.execute(
        "INSERT INTO activity_logs (user_email, action, details, created_at) VALUES (?, ?, ?, ?)",
        (created_by, "CAMPAIGN_CREATED", f"{name} ({target_accounts} accounts)", _utc_now_iso()),
    )
    conn.commit()
    conn.close()
    return campaign_id


def load_campaigns_df(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Load saved campaigns from SQLite."""
    conn = get_connection(db_path)
    df = pd.read_sql_query("SELECT * FROM campaigns ORDER BY id DESC", conn)
    conn.close()
    return df


def log_activity(user_email: str, action: str, details: str = "", db_path: str | Path = DB_PATH) -> None:
    """Record a lightweight audit event."""
    conn = get_connection(db_path)
    conn.execute(
        "INSERT INTO activity_logs (user_email, action, details, created_at) VALUES (?, ?, ?, ?)",
        (user_email, action, details, _utc_now_iso()),
    )
    conn.commit()
    conn.close()


_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


def run_safe_sql(query: str, db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Execute a validated read-only SQL query against the analytics tables."""
    cleaned = query.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Please enter a SQL query.")
    if ";" in cleaned:
        raise ValueError("Only a single read-only SQL statement is allowed.")
    first_word = cleaned.split()[0].upper()
    if first_word not in {"SELECT", "WITH"}:
        raise ValueError("Only SELECT and WITH (CTE) read-only queries are permitted.")
    if _FORBIDDEN_SQL.search(cleaned):
        raise ValueError("Query blocked: only read-only analytical queries are allowed.")

    # Block direct queries to the users credentials table
    if re.search(r"\busers\b", cleaned, re.IGNORECASE):
        raise ValueError("Access to the authentication table is restricted in SQL Studio.")

    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(cleaned, conn)
    finally:
        conn.close()
    return df


def get_sql_schema_summary(db_path: str | Path = DB_PATH) -> dict[str, list[str]]:
    """Return available analytical table names and column lists for SQL Studio."""
    allowed = ["customers", "predictions", "monthly_metrics", "campaigns", "datasets_meta"]
    conn = get_connection(db_path)
    schema: dict[str, list[str]] = {}
    for table in allowed:
        try:
            cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
            if cols:
                schema[table] = [f"{r['name']} ({r['type'] or 'TEXT'})" for r in cols]
        except sqlite3.Error:
            continue
    conn.close()
    return schema
