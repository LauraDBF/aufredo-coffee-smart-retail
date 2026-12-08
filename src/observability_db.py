import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "local_db", "model_observability.db")

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                model_name TEXT,
                granularity TEXT DEFAULT 'daily',
                params TEXT,
                mae REAL,
                rmse REAL,
                r2 REAL,
                wape REAL,
                training_time_seconds REAL,
                status TEXT DEFAULT 'candidate',
                mlflow_run_id TEXT
            )
            """
        )
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(training_runs)").fetchall()
        }
        migrations = {
            "source": "TEXT DEFAULT 'index_1'",
            "feature_version": "INTEGER",
            "model_path": "TEXT",
            "wape": "REAL",
            "train_through_date": "TEXT",
            "holdout_end_date": "TEXT",
            "cv_residual_q10": "REAL",
            "cv_residual_q90": "REAL",
            "cv_residual_count": "INTEGER",
        }
        for column, definition in migrations.items():
            if column not in columns:
                conn.execute(f"ALTER TABLE training_runs ADD COLUMN {column} {definition}")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_promotions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                run_id INTEGER,
                action TEXT,
                FOREIGN KEY(run_id) REFERENCES training_runs(id)
            )
            """
        )