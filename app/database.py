import sqlite3
import json
from datetime import datetime

DB_PATH = "/home/sanse/ml-benchmark/results/benchmark.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT,
            runtime TEXT,
            precision TEXT,
            avg_latency_ms REAL,
            min_latency_ms REAL,
            max_latency_ms REAL,
            throughput_rps REAL,
            memory_mb REAL,
            runs INTEGER,
            timestamp TEXT
        )
    ''')
    conn.commit()
    conn.close()

def save_result(result: dict):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO results (model_name, runtime, precision, avg_latency_ms,
        min_latency_ms, max_latency_ms, throughput_rps, memory_mb, runs, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        result["model_name"], result["runtime"], result["precision"],
        result["avg_latency_ms"], result["min_latency_ms"], result["max_latency_ms"],
        result["throughput_rps"], result["memory_mb"], result["runs"],
        datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()

def get_all_results():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM results ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    columns = ["id","model_name","runtime","precision","avg_latency_ms",
               "min_latency_ms","max_latency_ms","throughput_rps",
               "memory_mb","runs","timestamp"]
    return [dict(zip(columns, row)) for row in rows]
