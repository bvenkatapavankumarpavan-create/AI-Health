import sqlite3
import os

def inject_doctors():
    print("="*50)
    print("Injecting New Doctors into Nexus.db...")
    print("="*50)
    
    # Locate the database
    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(base_dir, 'app', 'Nexus.db')
    
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    # The new staff to add: (username, password, full_name, specialty, weight, habits)
    new_doctors = [
        ('dr_chen', 'doc123', 'Dr. Alan Chen', 'Cardiology', 'N/A', 'N/A'),
        ('dr_sarah', 'doc123', 'Dr. Sarah Jenkins', 'Neurology', 'N/A', 'N/A'),
        ('dr_patel', 'doc123', 'Dr. Vikram Patel', 'Orthopedics', 'N/A', 'N/A'),
        ('dr_emily', 'doc123', 'Dr. Emily Carter', 'General Surgery', 'N/A', 'N/A')
    ]
    
    for doc in new_doctors:
        try:
            # Insert them with the 'doctor' role
            c.execute("INSERT INTO users (role, username, password, full_name, extra_info, weight, habits) VALUES ('doctor', ?, ?, ?, ?, ?, ?)", doc)
            print(f"[SUCCESS] Added {doc[2]} ({doc[3]})")
        except sqlite3.IntegrityError:
            print(f"[SKIPPED] {doc[2]} already exists in the system.")
            
    conn.commit()
    conn.close()
    print("="*50)
    print("Injection Complete! You can now view the updated staff directory.")

if __name__ == "__main__":
    inject_doctors()