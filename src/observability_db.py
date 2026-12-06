import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.path.join(BASE_DIR, "data", "local_db", "model_observability.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            model_name TEXT,
            params TEXT,
            mae REAL, rmse REAL, r2 REAL,
            training_time_seconds REAL, -- <--- NOVA COLUNA
            status TEXT DEFAULT 'candidate',
            mlflow_run_id TEXT
        )
    ''')
    # Tabela de Promoções/Rollbacks
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_promotions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            run_id INTEGER,
            action TEXT, -- promote, rollback
            previous_production_id INTEGER,
            FOREIGN KEY(run_id) REFERENCES training_runs(id)
        )
    ''')
    conn.commit()
    conn.close()