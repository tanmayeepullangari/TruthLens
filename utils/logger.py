import sqlite3
import os
from datetime import datetime

# Path definition ensuring it creates in the TruthLens/database directory
DB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database')
DB_PATH = os.path.join(DB_DIR, 'reviews.db')

def init_db():
    if not os.path.exists(DB_DIR):
        os.makedirs(DB_DIR)
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS review_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            prediction TEXT,
            confidence REAL,
            risk_level TEXT,
            max_similarity REAL,
            timestamp DATETIME
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction(text, prediction, confidence, risk_level, max_sim):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        'INSERT INTO review_logs (text, prediction, confidence, risk_level, max_similarity, timestamp) VALUES (?, ?, ?, ?, ?, ?)',
        (text, prediction, confidence, risk_level, max_sim, datetime.now())
    )
    conn.commit()
    conn.close()

def get_recent_reviews(limit=50):
    if not os.path.exists(DB_PATH):
        return []
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT text FROM review_logs ORDER BY timestamp DESC LIMIT ?', (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [row[0] for row in rows]

def get_all_logs():
    if not os.path.exists(DB_PATH):
        return []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM review_logs ORDER BY timestamp DESC')
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def delete_log(log_id):
    if not os.path.exists(DB_PATH):
        return
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('DELETE FROM review_logs WHERE id = ?', (log_id,))
    conn.commit()
    conn.close()
    
def get_stats():
    if not os.path.exists(DB_PATH):
        return {"total": 0, "fake": 0, "genuine": 0}
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT prediction, COUNT(*) FROM review_logs GROUP BY prediction')
    rows = cursor.fetchall()
    conn.close()
    
    stats = {"total": 0, "fake": 0, "genuine": 0}
    for row in rows:
        label = row[0].lower()
        count = row[1]
        stats["total"] += count
        if label == "fake":
            stats["fake"] = count
        elif label == "genuine":
            stats["genuine"] = count
            
    return stats
