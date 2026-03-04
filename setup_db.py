import sqlite3
import os
import random

def build_nexus_database():
    print("="*50)
    print("Initializing Nexus Offline Medical Database (Clinical Tier)...")
    print("="*50)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(base_dir, 'app', 'Nexus.db')
    
    # Remove old DB if it exists to ensure clean schema change
    if os.path.exists(db_path):
        os.remove(db_path)
        print("[INFO] Old Database removed for schema upgrade.")

    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    # --- TABLE 1: SYSTEM USERS (Now with Clinical Data) ---
    # extra_info = Reason for visit / Specialty
    # weight = e.g., "75 kg"
    # habits = e.g., "Smoker (10 years)", "Non-Smoker"
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT, 
                    role TEXT NOT NULL, 
                    username TEXT UNIQUE NOT NULL, 
                    password TEXT NOT NULL,
                    full_name TEXT,
                    extra_info TEXT,
                    weight TEXT,
                    habits TEXT
                )''')

    # --- TABLE 2: AI PREDICTION RECORDS (Now remembering the Heatmap file) ---
    c.execute('''CREATE TABLE IF NOT EXISTS ai_predictions (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_name TEXT,
                    scan_type TEXT,
                    ai_diagnosis TEXT,
                    confidence REAL,
                    heatmap_file TEXT,
                    date_scanned TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )''')

    # 1. INJECT ADMINS & DOCTORS (Standard data)
    c.execute("INSERT INTO users (role, username, password, full_name, extra_info) VALUES ('admin', 'admin', 'admin123', 'Super Admin', 'System')")
    c.execute("INSERT INTO users (role, username, password, full_name, extra_info, weight, habits) VALUES ('doctor', 'mahima', 'mahima', 'Dr. Mahima', 'Pulmonology', 'N/A', 'N/A')")

    # 2. INJECT PATIENTS WITH CLINICAL DATA
    reasons = ["Chest Pain", "Persistent Cough", "Shortness of Breath", "Routine Checkup"]
    habits_list = ["Non-Smoker", "Smoker (5 years)", "Smoker (20+ years)", "Occasional Drinker"]
    
    for i in range(6, 26):
        name = f"Patient_{i}"
        username = name.lower()
        reason = random.choice(reasons)
        weight = f"{random.randint(60, 100)} kg"
        habit = random.choice(habits_list)
        c.execute("INSERT INTO users (role, username, password, full_name, extra_info, weight, habits) VALUES ('patient', ?, 'pat123', ?, ?, ?, ?)", (username, name, reason, weight, habit))
    
    # Inject specific demo patient_5
    c.execute("INSERT INTO users (role, username, password, full_name, extra_info, weight, habits) VALUES ('patient', 'patient_5', 'pat123', 'Patient_5', 'Severe Cough', '82 kg', 'Smoker (15 years)')")

    # 3. INJECT DUMMY AI RECORDS (Using a placeholder image for demo history)
    # Note: In a real run, these would be actual filenames. For now, we use a placeholder.
    dummy_predictions = [
        ("Patient_5", "Chest X-Ray", "Pneumonia", 94.5, "placeholder_chest.png"),
        ("Patient_12", "Chest X-Ray", "Infiltration", 88.2, "placeholder_chest.png")
    ]
    c.executemany("INSERT INTO ai_predictions (patient_name, scan_type, ai_diagnosis, confidence, heatmap_file) VALUES (?, ?, ?, ?, ?)", dummy_predictions)
    
    conn.commit()
    conn.close()
    print("[SUCCESS] Nexus.db Rebuilt with Clinical Data columns and Image tracking!")
    print("="*50)

if __name__ == "__main__":
    build_nexus_database()