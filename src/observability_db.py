import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "local_db", "model_observability.db")

def init_db():
    # Garante que a pasta existe
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. Tabela de Runs de Treinamento
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            model_name TEXT,
            granularity TEXT, -- NOVO: 'daily' ou 'hourly'
            params TEXT,
            mae REAL, rmse REAL, r2 REAL,
            training_time_seconds REAL,
            status TEXT DEFAULT 'candidate',
            mlflow_run_id TEXT
        )
    ''')
    
    # Verifica se a coluna 'granularity' já existe (para bancos antigos)
    cursor.execute("PRAGMA table_info(training_runs)")
    colunas = [info[1] for info in cursor.fetchall()]
    if 'granularity' not in colunas:
        print("⚠️ Adicionando coluna 'granularity' à tabela existente...")
        cursor.execute("ALTER TABLE training_runs ADD COLUMN granularity TEXT DEFAULT 'daily'")

    # 2. Tabela de Promoções/Rollbacks (A QUE FALTOU!)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_promotions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            run_id INTEGER,
            action TEXT, -- 'promote' ou 'rollback'
            FOREIGN KEY(run_id) REFERENCES training_runs(id)
        )
    ''')
    
    conn.commit()
    conn.close()