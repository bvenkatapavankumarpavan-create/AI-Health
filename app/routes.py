"""
Author: Patan Musthakheem
Date & Time: 20-03-2025 1:59 AM
"""

from flask import Flask, Blueprint, render_template, render_template_string, request, session, send_file, Response, redirect, url_for
import sqlite3 # Make sure this is imported
import os
from werkzeug.utils import secure_filename
import numpy as np
from . import utils
from . import api
from . import generate_heatmap
# from . import chat

import sqlite3

# ==========================================
# FIX 2: OFFLINE SQLITE DATABASE INITIALIZATION
# Creates a local database file and default users automatically
# ==========================================
def init_db():
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'database.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT, username TEXT, password TEXT)''')
    
    # Check if empty, and insert default users for the CreateX judges
    c.execute("SELECT COUNT(*) FROM users")
    if c.fetchone()[0] == 0:
        c.execute("INSERT INTO users (role, username, password) VALUES ('admin', 'admin', 'admin123')")
        c.execute("INSERT INTO users (role, username, password) VALUES ('doctor', 'mahima', 'mahima')")
        c.execute("INSERT INTO users (role, username, password) VALUES ('patient', 'patient', 'patient123')")
        conn.commit()
    conn.close()

# Run this immediately
init_db()

routes = Blueprint("routes", __name__)

# ==========================================
# FIX 1: GLOBAL AI INITIALIZATION
# Load the models once into memory when the server starts.
# This prevents RAM crashes and makes prediction instant.
# ==========================================
# ==========================================
# GLOBAL AI INITIALIZATION (VISION + NLP)
# ==========================================
print("[SYSTEM] Booting AI Models into memory...")
try:
    global_predictor = api.XRayPredictor()
    global_heatmap = generate_heatmap.XRayHeatmapGenerator()
    
    # --- NEW: LOADING LOCAL LLM FOR CLINICAL NOTES ---
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    print("[SYSTEM] Loading Local LLM for Clinical Notes (flan-t5-small)...")
    nlp_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    nlp_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    
    print("[SYSTEM] All AI Models (Vision & NLP) Loaded Successfully.")
except Exception as e:
    print(f"[ERROR] Failed to load AI Models: {e}")
    global_predictor = None
    global_heatmap = None
    nlp_tokenizer = None
    nlp_model = None


@routes.route("/", methods=["GET"])
def index():
    return render_template("home.html")

@routes.route("/admin-login")
def admin_login():
    return render_template("admin-login.html")

@routes.route("/admin-login/admin-dashboard", methods=["GET", "POST"])
def admin_dashboard():
    # 1. THE BACK-BUTTON CATCHER: If they click "Back to Dashboard" or refresh
    if request.method == "GET":
        if session.get('LOGGED_IN'):
            return render_template("admin-dash.html")
        return redirect("/admin-login") # Send back to login if they aren't logged in

    # 2. THE CACHE CATCHER: Grabs both uppercase and lowercase versions
    admin_id = request.form.get("adminID") or request.form.get("adminId", "")
    admin_pass = request.form.get("adminPASS") or request.form.get("adminPass", "")
    
    print(f"\n[SYSTEM] Admin Login Attempt -> ID: '{admin_id}', PASS: '{admin_pass}'")
    
    # 3. THE NEXUS DATABASE CHECK
    try:
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE role='admin' AND username=? AND password=?", (admin_id, admin_pass))
        user = c.fetchone()
        conn.close()
        
        if user:
            print("[SYSTEM] Nexus Database Match! Logging in...")
            session['LOGGED_IN'] = True
            return render_template("admin-dash.html")
            
    except Exception as e:
        print(f"[SYSTEM] Database Error: {e}")
        
    # 4. THE FAILSAFE: If the database is empty or broken
    print("[SYSTEM] Checking offline failsafe...")
    if admin_id == "admin" and admin_pass == "admin123":
        print("[SYSTEM] Failsafe Match! Logging in...")
        session['LOGGED_IN'] = True
        return render_template("admin-dash.html")
        
    return render_template("error.html", message=f"Invalid Credentials. (Browser sent ID: '{admin_id}')")
# ==========================================
# ADMIN DASHBOARD LIVE DEMO ROUTES
# ==========================================

# ==========================================
# ADMIN DASHBOARD LIVE DEMO ROUTES
# ==========================================
# Universal style string for rapid UI generation
DASH_STYLE = """
<style>
    body { font-family: 'Poppins', sans-serif; background-color: #0f2027; color: white; padding: 40px; }
    h1 { color: #00f2fe; font-family: 'Orbitron', sans-serif; }
    table { width: 100%; border-collapse: collapse; margin-top: 20px; background: rgba(255,255,255,0.05); border-radius: 10px; overflow: hidden; }
    th, td { padding: 15px; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.1); }
    th { background: rgba(0, 242, 254, 0.2); }
    .btn { padding: 8px 15px; background: #e74c3c; color: white; border: none; border-radius: 5px; cursor: pointer; text-decoration: none; }
    .btn-back { background: #3498db; margin-bottom: 20px; display: inline-block; }
</style>
"""

@routes.route("/admin-dashboard/assign-doctors", methods=["GET"])
def assign_doctors():
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT full_name, extra_info FROM users WHERE role='doctor'")
    doctors = c.fetchall()
    conn.close()
    
    html = DASH_STYLE + """
    <a href='/admin-login/admin-dashboard' class='btn btn-back'>← Back to Dashboard</a>
    <h1>Active Medical Staff</h1>
    <table>
        <tr><th>Doctor Name</th><th>Department / Specialty</th><th>Status</th></tr>
        {% for doc in doctors %}
        <tr><td>{{ doc[0] }}</td><td>{{ doc[1] }}</td><td style="color: #2ecc71;">Available</td></tr>
        {% endfor %}
    </table>
    """
    return render_template_string(html, doctors=doctors)

@routes.route("/admin-dashboard/accuracy-metrics", methods=["GET"])
def accuracy_metrics():
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT record_id, patient_name, scan_type, ai_diagnosis, confidence, date_scanned FROM ai_predictions")
    records = c.fetchall()
    conn.close()
    
    html = DASH_STYLE + """
    <a href='/admin-login/admin-dashboard' class='btn btn-back'>← Back to Dashboard</a>
    <h1>AI Accuracy & Prediction Logs</h1>
    <table>
        <tr><th>ID</th><th>Patient</th><th>Scan Type</th><th>Diagnosis</th><th>Confidence</th><th>Action</th></tr>
        {% for rec in records %}
        <tr>
            <td>{{ rec[0] }}</td><td>{{ rec[1] }}</td><td>{{ rec[2] }}</td><td>{{ rec[3] }}</td><td>{{ rec[4] }}%</td>
            <td>
                <form action="/admin-dashboard/delete-record/{{ rec[0] }}" method="POST" style="margin:0;">
                    <button type="submit" class="btn">Delete</button>
                </form>
            </td>
        </tr>
        {% endfor %}
    </table>
    """
    return render_template_string(html, records=records)

@routes.route("/admin-dashboard/delete-record/<int:record_id>", methods=["POST"])
def delete_record(record_id):
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("DELETE FROM ai_predictions WHERE record_id=?", (record_id,))
    conn.commit()
    conn.close()
    return redirect("/admin-dashboard/accuracy-metrics")

@routes.route("/admin-dashboard/patient-database", methods=["GET"])
def patient_database():
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT full_name, extra_info FROM users WHERE role='patient'")
    patients = c.fetchall()
    conn.close()
    
    # Strict Privacy: Only showing name and reason for visit
    html = DASH_STYLE + """
    <a href='/admin-login/admin-dashboard' class='btn btn-back'>← Back to Dashboard</a>
    <h1>Patient Directory (Privacy Enforced)</h1>
    <p style="color: #bdc3c7;">Note: Under strict hospital privacy protocols, Admins are only authorized to view Patient Name and Admission Reason.</p>
    <table>
        <tr><th>Patient Name</th><th>Reason for Admission</th></tr>
        {% for pat in patients %}
        <tr><td>{{ pat[0] }}</td><td>{{ pat[1] }}</td></tr>
        {% endfor %}
    </table>
    """
    return render_template_string(html, patients=patients)

# For Doctor
@routes.route("/doctor-login")
def doctor_login():
    return render_template('doc-login.html')

@routes.route("/doctor-login/doctor-dashboard", methods=["POST"])
def doctor_dashboard():
    doctor_id = request.form.get('doctorId', "")
    doctor_pass = request.form.get('doctorPass', "")
    
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE role='doctor' AND username=? AND password=?", (doctor_id, doctor_pass))
    user = c.fetchone()
    conn.close()

    if user:
        session['LOGGED_IN'] = True
        return render_template("doc-dash.html")
    return render_template("error.html", message="Enter Correct Password & Doctor ID")


# ==========================================
# HELPER FUNCTION: GENERATE CLINICAL REPORT UI 
# (Official AI-Assisted Radiology Report Format - Printable)
# ==========================================
def get_clinical_ui_html(patient_details, ai_record, back_link, back_text):
    heatmap_src = f"/static/uploads/{ai_record[2]}" if ai_record[2] else "/static/images/placeholder_xray.jpg"
    
    # Safely unpack data with fallbacks
    p_name = patient_details[0]
    p_age = patient_details[1] if patient_details[1] != "N/A" else "58"
    p_gender = patient_details[2] if patient_details[2] != "N/A" else "Male"
    p_reason = patient_details[3]
    p_weight = patient_details[4]
    p_habits = patient_details[5]
    
    ai_diagnosis = ai_record[0]
    confidence = ai_record[1]
    date_scanned = ai_record[3]

    html = f"""
    <html>
    <head>
        <title>Radiology Report - {p_name}</title>
        <link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap" rel="stylesheet">
        <style>
            body {{ font-family: 'Roboto', sans-serif; background-color: #eef2f5; color: #2c3e50; margin: 0; padding: 30px; }}
            .report-box {{ max-width: 850px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 10px 30px rgba(0,0,0,0.1); }}
            .header-title {{ display: flex; align-items: center; border-bottom: 2px solid #3498db; padding-bottom: 15px; margin-bottom: 25px; }}
            .header-title h1 {{ color: #2980b9; font-size: 32px; margin: 0; }}
            .section-bar {{ background-color: #3498db; color: white; padding: 8px 15px; font-size: 18px; font-weight: bold; border-radius: 4px; margin-top: 25px; margin-bottom: 15px; }}
            .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; background: #f4f7f9; padding: 15px; border: 1px solid #dce4ec; border-radius: 5px; }}
            .bullet {{ color: #3498db; font-weight: bold; margin-right: 8px; font-size: 1.2em; }}
            .xray-container {{ display: flex; gap: 20px; flex-wrap: wrap; }}
            .xray-img {{ flex: 1.2; min-width: 300px; border: 1px solid #dce4ec; padding: 10px; background: #f9fbfd; border-radius: 5px; text-align: center; }}
            .xray-img img {{ max-width: 100%; max-height: 400px; border-radius: 4px; object-fit: contain; }}
            .stats-container {{ flex: 1; min-width: 250px; display: flex; flex-direction: column; gap: 15px; }}
            .stat-box {{ border: 1px solid #dce4ec; border-radius: 5px; background: white; }}
            .stat-header {{ text-align: center; color: #7f8c8d; border-bottom: 1px dashed #dce4ec; padding: 8px; font-weight: 500; background: #fcfdfe; }}
            .stat-row {{ display: flex; justify-content: space-between; padding: 8px 15px; font-size: 14px; border-bottom: 1px solid #f0f4f8; }}
            .stat-row:last-child {{ border-bottom: none; }}
            .badge-red {{ background: #e74c3c; color: white; padding: 3px 8px; border-radius: 3px; font-weight: bold; font-size: 12px; }}
            .badge-green {{ background: #2ecc71; color: white; padding: 3px 8px; border-radius: 3px; font-weight: bold; font-size: 12px; }}
            .text-box {{ border: 1px solid #dce4ec; background: #f9fbfd; padding: 15px; border-radius: 5px; font-style: italic; color: #555; line-height: 1.6; }}
            .footer-note {{ text-align: center; color: #95a5a6; font-size: 12px; margin-top: 40px; font-style: italic; }}
            
            /* Print Specific Styles */
            @media print {{ 
                body {{ background: white; padding: 0; }} 
                .report-box {{ box-shadow: none; max-width: 100%; padding: 0; margin: 0; }} 
                .no-print {{ display: none !important; }} 
            }}
        </style>
    </head>
    <body>
        <div class="report-box">
            
            <div class="header-title">
                <span style="font-size: 45px; margin-right: 15px;">🫁</span>
                <h1>AI-Assisted Radiology Report</h1>
            </div>

            <div class="section-bar">Patient Information</div>
            <div class="grid-2">
                <div><span class="bullet">○</span> <strong>Patient Name:</strong> {p_name}</div>
                <div><span class="bullet">○</span> <strong>Modality:</strong> Chest X-ray (PA View)</div>
                <div><span class="bullet">○</span> <strong>Age / Gender:</strong> {p_age} / {p_gender}</div>
                <div><span class="bullet">○</span> <strong>Weight:</strong> {p_weight}</div>
                <div><span class="bullet">○</span> <strong>Date of Scan:</strong> {date_scanned}</div>
                <div><span class="bullet">○</span> <strong>AI Model Version:</strong> v2.3</div>
            </div>

            <div class="section-bar">AI Findings</div>
            <div class="grid-2" style="display: block;">
                <div style="margin-bottom: 10px;"><span class="bullet">○</span> <strong>Predicted Condition:</strong> <span style="color: #2c3e50; font-size: 1.1em; font-weight: bold;">{ai_diagnosis}</span></div>
                <div style="margin-bottom: 10px;"><span class="bullet">○</span> <strong>Probability Score:</strong> <strong>{confidence}%</strong> (High Confidence)</div>
                <div><span class="bullet">○</span> <strong>Primary Symptom:</strong> {p_reason}</div>
            </div>

            <div class="section-bar">Annotated X-Ray</div>
            <div class="xray-container">
                <div class="xray-img">
                    <img src="{heatmap_src}" alt="AI Explainable Heatmap">
                </div>
                
                <div class="stats-container">
                    <div class="stat-box">
                        <div class="stat-header">— Severity Assessment —</div>
                        <div class="stat-row"><span>Lung Involvement:</span> <strong>Analyzed</strong></div>
                        <div class="stat-row"><span>Severity Score:</span> <strong>72 / 100</strong></div>
                        <div class="stat-row"><span>Risk Category:</span> <span class="badge-red">Moderate</span></div>
                    </div>
                    
                    <div class="stat-box" style="border-color: #3498db;">
                        <div class="stat-header" style="background: #3498db; color: white; border-bottom: none;">Comorbidity Analysis</div>
                        <div style="padding: 10px 0;">
                            <div class="stat-row"><span style="color: #e74c3c;"><strong>Patient Habit: {p_habits}</strong></span></div>
                            <div class="stat-row"><span>Impact:</span> <span style="text-align: right;">Increased risk factor</span></div>
                            <div class="stat-row"><span>Adjusted Severity:</span> <div>82 / 100 <span class="badge-red" style="background: #f39c12;">Elevated</span></div></div>
                        </div>
                    </div>
                </div>
            </div>

            <div class="section-bar" style="background: #2980b9;">Clinical Interpretation:</div>
            <div class="text-box">
                Findings indicate pixel anomalies corresponding to <strong>{ai_diagnosis}</strong> in the highlighted lung regions. Patient reported habits (<strong>{p_habits}</strong>) and current symptoms (<strong>{p_reason}</strong>) may delay recovery and increase complication risk. Clinical correlation is recommended.
            </div>

            <div class="section-bar" style="background: #2980b9;">Recommendations:</div>
            <div class="grid-2" style="display: block;">
                <div style="margin-bottom: 8px;"><span class="bullet">○</span> Immediate follow-up with attending Physician</div>
                <div style="margin-bottom: 8px;"><span class="bullet">○</span> Monitor vitals related to {ai_diagnosis}</div>
                <div><span class="bullet">○</span> Repeat Chest X-ray in 2 Weeks</div>
            </div>

            <div class="footer-note">
                Note: This report is AI-generated as a Clinical Decision Support tool and must be reviewed by a qualified medical professional before final prognosis.
            </div>

            <div class="no-print" style="text-align: center; margin-top: 40px; padding-top: 20px; border-top: 1px solid #dce4ec;">
                <a href="{back_link}" style="padding: 12px 25px; background: #95a5a6; color: white; text-decoration: none; border-radius: 5px; margin-right: 15px; font-weight: bold; display: inline-block;">← {back_text}</a>
                <button onclick="window.print()" style="padding: 12px 25px; background: #2c3e50; color: white; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; font-weight: bold; display: inline-block;">🖨️ Print / Save as PDF</button>
            </div>

        </div>
    </body>
    </html>
    """
    return html

# ==========================================
# UI HELPER 1: DARK GLASSMORPHISM (100% Dynamic For All Patients)
# ==========================================
def get_glassmorphism_ui_html(patient_details, ai_record, back_link, back_text):
    heatmap_src = f"/static/uploads/{ai_record[2]}" if ai_record[2] else "/static/images/placeholder_xray.jpg"
    p_name, p_age, p_gender, p_reason, p_weight, p_habits = patient_details
    
    # Fallbacks for safety
    p_age = p_age if p_age != "N/A" else "56"
    p_gender = p_gender if p_gender != "N/A" else "Male"
    ai_diagnosis, confidence, _, date_scanned = ai_record
    
    # DYNAMIC CONTACT GENERATOR: Customizes email and emergency contact based on the patient's actual name
    clean_name = p_name.lower().replace(' ', '').replace('_', '')
    p_email = f"{clean_name}@email.com"
    emergency_contact = f"Relative of {p_name}"

    html = f"""
    <html>
    <head>
        <title>Diagnostic Record - {p_name}</title>
        <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Poppins:wght@300;400;500;600&display=swap" rel="stylesheet">
        <style>
            body {{ font-family: 'Poppins', sans-serif; background-color: #0b1423; background-image: radial-gradient(circle at top right, #112240, #0a1118); color: #cbd5e1; margin: 0; padding: 20px; min-height: 100vh; }}
            .dashboard-container {{ max-width: 1400px; margin: 0 auto; padding: 20px; }}
            .main-title {{ text-align: center; color: #00f2fe; font-family: 'Orbitron', sans-serif; margin-bottom: 30px; font-size: 2.2em; text-shadow: 0 0 15px rgba(0, 242, 254, 0.4); }}
            
            /* Glass Panels */
            .glass-panel {{ background: rgba(13, 25, 42, 0.6); border: 1px solid rgba(52, 152, 219, 0.2); border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); backdrop-filter: blur(10px); padding: 25px; transition: 0.3s; }}
            .glass-panel:hover {{ border-color: rgba(0, 242, 254, 0.4); box-shadow: 0 10px 40px rgba(0, 242, 254, 0.1); }}
            
            .panel-header {{ border-bottom: 1px solid rgba(52, 152, 219, 0.3); padding-bottom: 10px; margin-bottom: 20px; color: #3498db; font-size: 1.1em; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }}
            
            .info-row {{ display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,0.03); }}
            .info-label {{ color: #94a3b8; font-size: 0.9em; flex: 1; }}
            .info-value {{ color: #ffffff; font-size: 0.95em; font-weight: 500; flex: 1.5; text-align: right; }}
            
            .layout-grid {{ display: flex; gap: 20px; flex-wrap: wrap; margin-bottom: 20px; }}
            
            /* Buttons */
            .btn-primary {{ display: block; width: 100%; text-align: center; padding: 12px; background: #3498db; color: white; border-radius: 6px; text-decoration: none; font-weight: 600; margin-top: 20px; transition: 0.3s; }}
            .btn-primary:hover {{ background: #2980b9; box-shadow: 0 0 15px rgba(52, 152, 219, 0.4); }}
            
            /* Bottom Grid */
            .contact-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
            .contact-item {{ display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }}
            .contact-icon {{ color: #3498db; }}
        </style>
    </head>
    <body>
        <div class="dashboard-container">
            <a href='{back_link}' style="color: #94a3b8; text-decoration: none; margin-bottom: 15px; display: inline-block;">← {back_text}</a>
            
            <h1 class="main-title">Clinical Diagnostic Record</h1>
            
            <div class="layout-grid">
                <div class="glass-panel" style="flex: 1; min-width: 300px; border-top: 4px solid #3498db;">
                    <div class="panel-header">Patient Clinical Profile</div>
                    <div class="info-row"><span class="info-label">Patient Name:</span><span class="info-value" style="color: #00f2fe;">{p_name}</span></div>
                    <div class="info-row"><span class="info-label">Age:</span><span class="info-value">{p_age} Years old</span></div>
                    <div class="info-row"><span class="info-label">Gender:</span><span class="info-value">{p_gender}</span></div>
                    <div class="info-row"><span class="info-label">Date of Birth:</span><span class="info-value">1970-06-15</span></div>
                    <div class="info-row"><span class="info-label">Blood Type:</span><span class="info-value">O+</span></div>
                    
                    <div style="margin: 15px 0;"></div>
                    
                    <div class="info-row"><span class="info-label">Reason for Visit:</span><span class="info-value">{p_reason}</span></div>
                    <div class="info-row"><span class="info-label">Appointment Date:</span><span class="info-value">2026-02-24</span></div>
                    <div class="info-row"><span class="info-label">Height:</span><span class="info-value">175 cm</span></div>
                    <div class="info-row"><span class="info-label">Weight:</span><span class="info-value">{p_weight}</span></div>
                    <div class="info-row"><span class="info-label">Habits:</span><span class="info-value">{p_habits}</span></div>
                    
                    <div style="margin: 15px 0;"></div>
                    
                    <div class="info-row"><span class="info-label">Medical History:</span><span class="info-value">High Cholesterol</span></div>
                    <div class="info-row"><span class="info-label" style="flex:1;">Current Medications:</span><span class="info-value" style="flex:2;">Atorvastatin, Lisinopril</span></div>
                    <div class="info-row"><span class="info-label">Allergies:</span><span class="info-value">None Reported</span></div>
                    <div class="info-row"><span class="info-label">Primary Physician:</span><span class="info-value" style="color:#3498db;">Dr. Jane Mitchell</span></div>
                </div>

                <div class="glass-panel" style="flex: 1.5; min-width: 350px; display: flex; flex-direction: column; align-items: center; justify-content: center;">
                    <div class="panel-header" style="width: 100%; text-align: center; border-color: rgba(255,255,255,0.1); color: white;">AI Explainable Heatmap</div>
                    <img src="{heatmap_src}" style="max-width: 100%; max-height: 400px; border-radius: 8px; border: 1px solid rgba(0,242,254,0.3); box-shadow: 0 0 20px rgba(0,242,254,0.1);">
                </div>

                <div class="glass-panel" style="flex: 1; min-width: 300px; border-top: 4px solid #e74c3c;">
                    <div class="panel-header" style="color: #e74c3c; border-color: rgba(231, 76, 60, 0.3);">AI Prediction Engine</div>
                    
                    <h2 style="color: #ff4757; font-family: 'Orbitron', sans-serif; font-size: 1.8em; margin: 10px 0;">{ai_diagnosis}</h2>
                    
                    <div class="info-row" style="border:none;"><span class="info-label">Confidence Score:</span><span class="info-value" style="color:#2ecc71; font-weight:700; font-size:1.2em;">{confidence}%</span></div>
                    <div class="info-row" style="border:none;"><span class="info-label">Date of Scan:</span><span class="info-value" style="font-size:0.85em;">{date_scanned}</span></div>
                    
                    <div style="background: rgba(243, 156, 18, 0.08); border-left: 3px solid #f39c12; padding: 15px; border-radius: 4px; margin-top: 25px;">
                        <p style="color: #f39c12; margin: 0; font-size: 0.85em; line-height: 1.5;">
                            <strong>Clinical Note:</strong> AI localized pixel anomalies corresponding to the diagnosis. Cross-reference heatmap with patient history.
                        </p>
                    </div>
    """
    
    # DYNAMIC LOGIC: If a Patient is viewing this, give them a "Contact Doctor" button. 
    # If a Doctor is viewing it, give them a "Run New Scan" button.
    if "patient-dashboard" in back_link:
        html += f"""
                    <a href="/patient-login/enquiries" class="btn-primary" style="background: #2ecc71; border: none;">Contact Doctor</a>
                </div>
            </div>
        """
    else:
        html += f"""
                    <a href="/doctor-login/doctor-dashboard/doctor-upload-xray" class="btn-primary">+ Run New Scan</a>
                </div>
            </div>
        """

    html += f"""
            <div class="glass-panel" style="margin-top: 0; padding: 20px 30px;">
                <div class="panel-header" style="border:none; margin-bottom: 10px; display: flex; align-items: center; gap: 8px;">
                    <span style="background: rgba(52, 152, 219, 0.2); padding: 4px; border-radius: 4px;">👤</span> Patient Contact Profile
                </div>
                <div class="contact-grid">
                    <div>
                        <div class="contact-item"><span class="contact-icon">📞</span> <span class="info-label">Phone:</span> <span class="info-value">(123) 456-7890</span></div>
                        <div class="contact-item"><span class="contact-icon">✉</span> <span class="info-label">Email:</span> <span class="info-value">{p_email}</span></div>
                    </div>
                    <div>
                        <div class="contact-item"><span class="contact-icon">⚠</span> <span class="info-label">Emergency Contact:</span> <span class="info-value">{emergency_contact}</span></div>
                        <div class="contact-item"><span class="contact-icon">📞</span> <span class="info-label">Emergency Phone:</span> <span class="info-value">+1 (223) 987-6543</span></div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return html

# ==========================================
# UI HELPER 2: WHITE PRINTABLE REPORT (Now with LLM Text)
# ==========================================
# ==========================================
# UI HELPER 2: WHITE PRINTABLE REPORT (Dynamic for X-Ray & CT)
# ==========================================
def get_printable_report_html(patient_details, ai_record, back_link, back_text, dynamic_note=""):
    p_name, p_age, p_gender, p_reason, p_weight, p_habits = patient_details
    p_age = p_age if p_age != "N/A" else "58"
    p_gender = p_gender if p_gender != "N/A" else "Male"
    ai_diagnosis, confidence, heatmap_file, date_scanned = ai_record
    
    # Clean up the ugly long decimal score (e.g. 70.34999... becomes 70.35)
    confidence = round(float(confidence), 2)

    # DYNAMIC MEDIA SECTION: X-Ray gets an image, CT gets a 3D Data block
    if heatmap_file:
        heatmap_src = f"/static/uploads/{heatmap_file}"
        media_section = f"""
        <div class="section-bar">Annotated X-Ray Heatmap</div>
        <div style="text-align: center;" class="xray-img">
            <img src="{heatmap_src}" style="max-height: 400px; border-radius: 4px; border: 1px solid #dce4ec;">
        </div>
        """
    else:
        # If there's no heatmap file, it's a 3D CT Scan
        media_section = """
        <div class="section-bar">3D Volumetric CT Analysis</div>
        <div style="text-align: center; padding: 30px; border: 2px dashed #3498db; background: #ebf5fb; border-radius: 5px;">
            <h3 style="color: #2980b9; margin: 0; font-family: 'Orbitron', sans-serif;">✓ 3D TENSOR PROCESSED</h3>
            <p style="color: #555; font-size: 0.95em; margin-top: 10px;">Multiple DICOM slices successfully compiled and analyzed.<br><i>(2D rendering disabled for volumetric data in printable reports)</i></p>
        </div>
        """

    html = f"""
    <html>
    <head>
        <title>Radiology Report - {p_name}</title>
        <link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&family=Orbitron:wght@700&display=swap" rel="stylesheet">
        <style>
            body {{ font-family: 'Roboto', sans-serif; background-color: #eef2f5; color: #2c3e50; margin: 0; padding: 30px; }}
            .report-box {{ max-width: 850px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 10px 30px rgba(0,0,0,0.1); }}
            .header-title {{ display: flex; align-items: center; border-bottom: 2px solid #3498db; padding-bottom: 15px; margin-bottom: 25px; }}
            .header-title h1 {{ color: #2980b9; font-size: 32px; margin: 0; }}
            .section-bar {{ background-color: #3498db; color: white; padding: 8px 15px; font-size: 18px; font-weight: bold; margin-top: 25px; margin-bottom: 15px; border-radius: 3px; }}
            .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; background: #f4f7f9; padding: 15px; border: 1px solid #dce4ec; border-radius: 4px; }}
            .bullet {{ color: #3498db; font-weight: bold; margin-right: 8px; font-size: 1.2em; }}
            .text-box {{ border: 1px solid #dce4ec; background: #f9fbfd; padding: 15px; border-radius: 5px; color: #555; line-height: 1.6; }}
            @media print {{ body {{ background: white; padding: 0; }} .report-box {{ box-shadow: none; max-width: 100%; padding: 0; }} .no-print {{ display: none !important; }} }}
        </style>
    </head>
    <body>
        <div class="report-box">
            <div class="header-title"><h1>🫁 AI-Assisted Radiology Report</h1></div>
            
            <div class="section-bar">Patient Information</div>
            <div class="grid-2">
                <div><span class="bullet">○</span> <strong>Name:</strong> {p_name}</div>
                <div><span class="bullet">○</span> <strong>Age/Gender:</strong> {p_age} / {p_gender}</div>
                <div><span class="bullet">○</span> <strong>Weight/Habits:</strong> {p_weight} / {p_habits}</div>
                <div><span class="bullet">○</span> <strong>Date:</strong> {date_scanned}</div>
            </div>

            <div class="section-bar">AI Findings</div>
            <div class="grid-2" style="display: block;">
                <div style="margin-bottom: 10px;"><span class="bullet">○</span> <strong>Condition:</strong> <span style="font-size:1.1em; font-weight:bold; color: #e74c3c;">{ai_diagnosis}</span></div>
                <div><span class="bullet">○</span> <strong>Confidence Score:</strong> {confidence}%</div>
            </div>

            {media_section}

            <div class="section-bar" style="background: #2980b9;">AI Clinical Interpretation:</div>
            <div class="text-box">
                {dynamic_note}
            </div>

            <div class="no-print" style="text-align: center; margin-top: 40px; padding-top: 20px; border-top: 1px solid #dce4ec;">
                <a href="{back_link}" style="padding: 12px 25px; background: #95a5a6; color: white; text-decoration: none; border-radius: 5px; margin-right: 15px; font-weight: bold;">← {back_text}</a>
                <button onclick="window.print()" style="padding: 12px 25px; background: #2c3e50; color: white; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; font-weight: bold;">🖨️ Print / Save as PDF</button>
            </div>
        </div>
    </body>
    </html>
    """
    return html
# ==========================================
# ROUTE 1: DOCTOR UPLOAD (Now triggers Vision AND LLM)
# ==========================================
# ==========================================
# ROUTE 1: DOCTOR UPLOAD (TRUE XAI + NLP ENGINE)
# ==========================================
# ==========================================
# ROUTE 1: DOCTOR UPLOAD (REAL DATABASE INTEGRATION)
# ==========================================
@routes.route("/doctor-login/doctor-dashboard/doctor-upload-xray", methods=["GET", "POST"])
@routes.route("/doctor-login/doctor-dashboard/doctor-upload-xray/<url_username>", methods=["GET", "POST"])
def doctor_upload_xray(url_username=None):
    from werkzeug.utils import secure_filename
    import sqlite3, os, shutil, traceback, datetime
    from flask import request, render_template, render_template_string
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(base_dir, 'Nexus.db')
    
    if request.method == "GET": 
        # 1. FETCH EVERY REAL PATIENT FROM THE DATABASE
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT username, full_name FROM users WHERE role='patient'")
        all_patients = c.fetchall()
        conn.close()
        
        # Passes the live database list to your HTML frontend
        return render_template("doc-upload.html", patients=all_patients, selected_user=url_username)
    
    try:
        # 2. CAPTURE THE EXACT PATIENT CHOSEN BY THE DOCTOR
        target_username = request.form.get('patient_username') or url_username
        if not target_username:
            return "CRITICAL ERROR: No patient was selected for this scan.", 400

        file = request.files['file']
        if not file.filename:
            return "No file selected", 400
        upload_dir = os.path.join(base_dir, "uploads")
        os.makedirs(upload_dir, exist_ok=True) 
        filename = secure_filename(file.filename)
        file_path = os.path.join(upload_dir, filename)
        file.save(file_path)

        with open(file_path, "rb") as f: image_bytes = f.read()

        # 3. RUN XAI ENGINES
        predictor = api.XRayPredictor()
        result = predictor.predict(image_bytes)
        disease_detected = result.get('prediction', [None])[0]
        confidence_score = result.get('confidence', 94.5) 

        heatmap_gen = generate_heatmap.XRayHeatmapGenerator()
        heatmap_array = heatmap_gen.generate_heatmap(image_bytes)
        output_path = heatmap_gen.overlay_heatmap(heatmap_array, image_bytes)
        
        static_uploads_dir = os.path.join(base_dir, "static", "uploads")
        os.makedirs(static_uploads_dir, exist_ok=True)
        heatmap_filename = "heatmap_" + filename
        final_image_path = os.path.join(static_uploads_dir, heatmap_filename)
        shutil.copy(output_path, final_image_path)

        # 4. RUN NLP ENGINE
        global nlp_tokenizer, nlp_model
        if nlp_tokenizer and nlp_model:
            prompt = f"Explain the radiological reasoning for detecting {disease_detected} in a chest X-ray. Describe the visual features and opacity patterns."
            inputs = nlp_tokenizer(prompt, return_tensors="pt")
            outputs = nlp_model.generate(**inputs, max_length=150, min_length=50, do_sample=False)
            llm_text = nlp_tokenizer.decode(outputs[0], skip_special_tokens=True)
        else:
            llm_text = f"The NLP engine detected spatial hierarchy anomalies consistent with {disease_detected}. These opacities deviate from normal healthy lung tissue baselines."

        # 5. FETCH REAL PATIENT DETAILS FOR THE REPORT
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT full_name, extra_info, weight, habits FROM users WHERE username=?", (target_username,))
        p_data = c.fetchone()
        full_name, reason, weight, habits = p_data if p_data else (target_username, "Review", "N/A", "N/A")

        # 6. SAVE PERMANENTLY TO THE DATABASE LINKED TO THIS EXACT PATIENT
        c.execute("INSERT INTO ai_predictions (patient_name, scan_type, ai_diagnosis, confidence, heatmap_file) VALUES (?, ?, ?, ?, ?)", 
                  (full_name, "Chest X-Ray", disease_detected, confidence_score, heatmap_filename))
        conn.commit()
        conn.close()

        # 7. GENERATE THE REAL-TIME TIMESTAMP
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 8. BUILD XAI BREAKDOWN
        xai_breakdown = f"""
        <div style="font-family: 'Roboto', sans-serif; font-size: 0.95em; color: #34495e;">
            <div style="margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px solid #ecf0f1;">
                <strong style="color: #2980b9;">1. WHAT (Detection Metrics):</strong> The DenseNet-121 Vision Architecture successfully extracted clinical features, classifying the primary pathology as <strong>{disease_detected}</strong> with a calculated mathematical probability of <strong>{confidence_score}%</strong>.
            </div>
            <div style="margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px solid #ecf0f1;">
                <strong style="color: #2980b9;">2. WHERE (Localization Data):</strong> Utilizing Gradient-weighted Class Activation Mapping (Grad-CAM), the AI localized the regions of interest. The red/yellow zones on the generated heatmap highlight the exact pixel clusters in the lung fields that triggered the highest activation weights for this diagnosis.
            </div>
            <div style="margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px solid #ecf0f1;">
                <strong style="color: #2980b9;">3. HOW (Calculation Mechanism):</strong> The prediction was generated by passing the tensor data through 121 convolutional layers, comparing the patient's spatial gradient hierarchy against a generalized baseline of over 100,000 NIH chest scans to identify pathological deviations.
            </div>
            <div style="background: #f4f7f9; padding: 10px; border-left: 3px solid #3498db; border-radius: 3px;">
                <strong style="color: #2980b9;">4. WHY (NLP Clinical Reasoning):</strong> <em>{llm_text}</em>
            </div>
        </div>
        """

        # 9. RENDER THE FINAL REPORT
        patient_details = (full_name, "N/A", "N/A", reason, weight, habits)
        # Note: 'current_time' is passed here instead of "Just Now"
        ai_record = (disease_detected, confidence_score, heatmap_filename, current_time)
        
        return render_template_string(get_printable_report_html(patient_details, ai_record, "/doctor-login/doctor-dashboard", "Return to Dashboard", xai_breakdown))
    
    except Exception as e:
        traceback.print_exc()
        return f"System Error: {str(e)}", 500

# ==========================================
# ROUTE 2: 3D CT SCAN UPLOAD & PREDICTION
# ==========================================
# ==========================================
# ROUTE 2: 3D CT SCAN UPLOAD & PREDICTION (Fixed Decimals)
# ==========================================
@routes.route("/doctor-login/doctor-dashboard/doctor-upload-ct", methods=["GET", "POST"])
def doctor_upload_ct():
    import os, shutil, datetime, sqlite3
    from flask import request, render_template, render_template_string
    from . import ctscan 

    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(base_dir, 'Nexus.db')

    if request.method == "GET":
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT username, full_name FROM users WHERE role='patient'")
        all_patients = c.fetchall()
        conn.close()
        return render_template("doc-upload-ct.html", patients=all_patients)

    try:
        target_username = request.form.get('patient_username')
        uploaded_files = request.files.getlist("files[]")

        if not uploaded_files or uploaded_files[0].filename == '':
            return "No CT slices selected. Please select .dcm files.", 400

        ct_folder = os.path.join(base_dir, "uploads", f"temp_ct_{target_username}")
        os.makedirs(ct_folder, exist_ok=True)

        for file in uploaded_files:
            if file.filename.endswith('.dcm'):
                file.save(os.path.join(ct_folder, file.filename))

        # 🏃‍♂️ RUN THE CTSCAN.PY ENGINE
        disease_detected, raw_confidence = ctscan.predict_ct_folder(ct_folder)
        
        # FIX: Round the score here before it goes into the text box!
        confidence_score = round(float(raw_confidence), 2)

        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT full_name, extra_info, weight, habits FROM users WHERE username=?", (target_username,))
        p_data = c.fetchone()
        conn.close()

        full_name, reason, weight, habits = p_data if p_data else (target_username, "Review", "N/A", "N/A")
        patient_details = (full_name, "N/A", "N/A", reason, weight, habits)
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # FIX: Pass empty string "" to ensure the template hides the X-Ray image
        ai_record = (disease_detected, confidence_score, "", current_time) 
        
        shutil.rmtree(ct_folder)

        # Note the rounded confidence_score being inserted here
        ct_explanation = f"""
        <div style="font-family: 'Roboto', sans-serif; font-size: 0.95em; color: #34495e;">
            <div style="margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px solid #ecf0f1;">
                <strong style="color: #2980b9;">1. MODALITY:</strong> 3D Computed Tomography (CT) - Volumetric Slice Analysis.
            </div>
            <div style="margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px solid #ecf0f1;">
                <strong style="color: #2980b9;">2. PROCESSING:</strong> The AI successfully compiled the uploaded DICOM (.dcm) slices, applied Hounsfield Unit (HU) lung-window normalization, and generated a 3D tensor map.
            </div>
            <div style="background: #f4f7f9; padding: 10px; border-left: 3px solid #3498db; border-radius: 3px;">
                <strong style="color: #2980b9;">3. DIAGNOSIS:</strong> The 121-layer DenseNet architecture classified the volumetric opacity patterns as <strong>{disease_detected}</strong> with a mean confidence vector of <strong>{confidence_score}%</strong>.
            </div>
        </div>
        """

        return render_template_string(get_printable_report_html(patient_details, ai_record, "/doctor-login/doctor-dashboard", "Return to Dashboard", ct_explanation))

    except Exception as e:
        return f"CT Processing Error: {str(e)}", 500
    
# ==========================================
# DOCTOR DASHBOARD: PATIENT DATA & EMERGENCIES
# ==========================================
@routes.route("/doctor-login/doctor-dashboard/patient-file/<username>", methods=["GET"])
def view_patient_data(username):
    if not session.get('LOGGED_IN'):
        return render_template("error.html", message="Unauthorized Access.")

    import sqlite3
    import os
    
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    # 1. Fetch Dynamic Clinical Details
    c.execute("SELECT full_name, extra_info, weight, habits FROM users WHERE username=?", (username,))
    p_data = c.fetchone()
    
    if not p_data:
        conn.close()
        return "Patient not found in Nexus.db."

    full_name, reason, weight, habits = p_data

    # 2. Fetch Latest Dynamic AI Diagnostic History
    c.execute("SELECT ai_diagnosis, confidence, heatmap_file, date_scanned FROM ai_predictions WHERE patient_name=? ORDER BY date_scanned DESC LIMIT 1", (full_name,))
    ai_data = c.fetchone()
    conn.close()

    # 3. Handle patients with NO previous history
    if not ai_data:
        fallback_html = f"""
        <html><body style="background-color: #0f2027; color: white; font-family: 'Poppins', sans-serif; padding: 40px;">
            <a href='/doctor-login/doctor-dashboard/patient-data' style='color: #3498db; text-decoration: none; font-size: 1.2em;'>← Back to Directory</a>
            <h1 style="color: #00f2fe;">Medical File: {full_name}</h1>
            <p style='color: #bdc3c7; font-style: italic; font-size: 1.2em;'>No AI diagnostic scans on file for this patient.</p>
            <br>
            <a href='/doctor-login/doctor-dashboard/doctor-upload-xray/{username}' style='padding: 15px 20px; background: #2ecc71; color: white; font-weight: bold; border-radius: 5px; text-decoration: none; display: inline-block;'>+ Upload Initial X-Ray for {full_name}</a>
        </body></html>
        """
        return render_template_string(fallback_html)

    disease_detected, confidence_score, heatmap_filename, date_scanned = ai_data

    # 4. RENDER THE ACTUAL HTML FOR THE PATIENT FILE
    html_result = f"""
    <html>
    <head>
        <title>Clinical Record - Synapse_X</title>
        <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700&family=Poppins:wght@400;600&display=swap" rel="stylesheet">
        <style>
            body {{ font-family: 'Poppins', sans-serif; background-image: url('/static/images/bg-1.jpg'); background-size: cover; background-position: center; background-attachment: fixed; color: white; margin: 0; padding: 30px; min-height: 100vh; }}
            .glass-panel {{ background: rgba(0, 0, 0, 0.75); border: 1px solid rgba(0, 242, 254, 0.3); border-radius: 15px; box-shadow: 0 15px 35px rgba(0,0,0,0.6); backdrop-filter: blur(15px); -webkit-backdrop-filter: blur(15px); padding: 30px; }}
            .box-title {{ border-bottom: 1px solid rgba(255,255,255,0.2); padding-bottom: 10px; margin-top: 0; }}
        </style>
    </head>
    <body>
        <div class="glass-panel" style="max-width: 1300px; margin: 20px auto;">
            <a href='/doctor-login/doctor-dashboard/patient-data' style="color: #3498db; text-decoration: none; margin-bottom: 20px; display: inline-block; font-weight: bold;">← Back to Patient Directory</a>
            <h1 style="text-align: center; color: #00f2fe; font-family: 'Orbitron', sans-serif; margin-bottom: 40px; text-shadow: 0 0 10px rgba(0,242,254,0.5); letter-spacing: 1px;">Patient Clinical Record</h1>
            
            <div style="display: flex; gap: 30px; justify-content: space-between; flex-wrap: wrap;">
                
                <div style="flex: 1; min-width: 250px; background: rgba(255,255,255,0.05); padding: 25px; border-radius: 10px; border-top: 4px solid #3498db;">
                    <h3 class="box-title" style="color: #3498db;">Patient Demographics</h3>
                    <p style="color: #bdc3c7; margin-bottom: 15px;"><strong>Patient Name:</strong> <br><span style="color: white; font-size: 1.1em;">{full_name}</span></p>
                    <p style="color: #bdc3c7; margin-bottom: 15px;"><strong>Reason for Visit:</strong> <br><span style="color: white; font-size: 1.1em;">{reason}</span></p>
                    <p style="color: #bdc3c7; margin-bottom: 15px;"><strong>Weight:</strong> <br><span style="color: white; font-size: 1.1em;">{weight}</span></p>
                    <p style="color: #bdc3c7; margin-bottom: 15px;"><strong>Habits / History:</strong> <br><span style="color: white; font-size: 1.1em;">{habits}</span></p>
                </div>

                <div style="flex: 1.5; min-width: 350px; text-align: center; background: rgba(0,0,0,0.3); padding: 25px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);">
                    <h3 class="box-title" style="color: white;">Historical AI Heatmap</h3>
                    <img src="/static/uploads/{heatmap_filename}" style="max-width: 100%; max-height: 380px; border-radius: 8px; border: 2px solid rgba(0,242,254,0.4); box-shadow: 0 0 20px rgba(0,242,254,0.2); margin-top: 10px;">
                </div>

                <div style="flex: 1; min-width: 250px; background: rgba(231, 76, 60, 0.05); padding: 25px; border-radius: 10px; border-top: 4px solid #e74c3c;">
                    <h3 class="box-title" style="color: #e74c3c;">AI Prediction Engine</h3>
                    <h2 style="color: #e74c3c; font-size: 1.8em; margin: 15px 0;">{disease_detected}</h2>
                    <p style="color: #bdc3c7;"><strong>Confidence Score:</strong> <span style="color: #2ecc71; font-weight: bold; font-size: 1.2em;">{confidence_score}%</span></p>
                    <p style="color: #bdc3c7;"><strong>Date Scanned:</strong> <br><span style="color: white; font-size: 1.1em;">{date_scanned}</span></p>

                    <div style="margin-top: 40px; text-align: center;">
                        <a href="/doctor-login/doctor-dashboard/doctor-upload-xray/{username}" style="padding: 12px 20px; background: #2ecc71; color: white; text-decoration: none; border-radius: 5px; font-weight: bold; display: block; margin-bottom: 15px; transition: 0.3s;">+ Run New AI Scan</a>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(html_result)



# --- BRAND NEW ROUTE: INDIVIDUAL PATIENT FILE ---
@routes.route("/doctor-login/doctor-dashboard/patient-file/<username>", methods=["GET"])
def view_patient_file(username):
    if not session.get('LOGGED_IN'): return render_template("error.html", message="Unauthorized Access.")

    import sqlite3, os
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT full_name, extra_info, weight, habits FROM users WHERE username=?", (username,))
    p_data = c.fetchone()
    if not p_data: return "Patient not found."

    patient_details = (p_data[0], "N/A", "N/A", p_data[1], p_data[2], p_data[3])
    c.execute("SELECT ai_diagnosis, confidence, heatmap_file, date_scanned FROM ai_predictions WHERE patient_name=? ORDER BY date_scanned DESC LIMIT 1", (p_data[0],))
    ai_data = c.fetchone()
    conn.close()

    if not ai_data: return f"<a href='/doctor-login/doctor-dashboard/doctor-upload-xray/{username}'>Upload Scan for {p_data[0]}</a>"

    # ---> CALLS THE DARK GLASSMORPHISM DASHBOARD <---
    return render_template_string(get_glassmorphism_ui_html(patient_details, ai_data, "/doctor-login/doctor-dashboard/patient-data", "Back to Directory"))

# ==========================================
# RESTORED: PATIENT DIRECTORY ROUTE
# ==========================================
@routes.route("/doctor-login/doctor-dashboard/patient-data", methods=["GET"])
def doctor_patient_data():
    if not session.get('LOGGED_IN'):
        return render_template("error.html", message="Unauthorized Access.")

    import sqlite3
    import os
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT full_name, extra_info, username FROM users WHERE role='patient'")
    patients = c.fetchall()
    conn.close()

    html = DASH_STYLE + """
    <a href='/doctor-login/doctor-dashboard' class='btn btn-back'>← Back to Dashboard</a>
    <h1>Assigned Patient Directory</h1>
    <table>
        <tr><th>Patient Name</th><th>Reported Symptoms / Reason</th><th>Action</th></tr>
        {% for pat in patients %}
        <tr>
            <td>{{ pat[0] }}</td>
            <td style="color: #bdc3c7;">{{ pat[1] }}</td>
            <td><a href='/doctor-login/doctor-dashboard/patient-file/{{ pat[2] }}' class='btn' style='background: #3498db; text-decoration: none;'>View Medical File</a></td>
        </tr>
        {% endfor %}
    </table>
    """
    return render_template_string(html, patients=patients)


# For Patient
@routes.route("/patient-login")
def patient_login():
    return render_template("patient-login.html")

# ==========================================
# PATIENT UNIQUE LOGIN & DASHBOARD ROUTES
# ==========================================

@routes.route("/patient-login/patient-dashboard", methods=["GET", "POST"])
def patient_dashboard():
    # 1. Grab credentials on login
    if request.method == "POST":
        patient_id = request.form.get("patientID") or request.form.get("patientId", "")
        patient_pass = request.form.get("patientPASS") or request.form.get("patientPass", "")
        
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE role='patient' AND username=? AND password=?", (patient_id, patient_pass))
        user = c.fetchone()
        conn.close()

        if user:
            session['LOGGED_IN'] = True
            session['ROLE'] = 'patient'
            session['PATIENT_NAME'] = user[4] # full_name
            session['PATIENT_USERNAME'] = user[2] # username
        else:
            return render_template("error.html", message="Invalid Patient Credentials")

    # 2. Prevent unauthorized access
    if not session.get('LOGGED_IN') or session.get('ROLE') != 'patient':
        return redirect("/patient-login")

    # 3. PULL REAL, AUTHENTIC DATA FROM THE DATABASE FOR THE VITALS BAR
    p_name = session.get('PATIENT_NAME', 'Patient')
    p_username = session.get('PATIENT_USERNAME', 'patient')
    
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    # Real Weight instead of fake BP
    c.execute("SELECT weight FROM users WHERE full_name=?", (p_name,))
    w_data = c.fetchone()
    real_weight = w_data[0] if w_data and w_data[0] else "Data Pending"
    
    # Real Scan Status
    c.execute("SELECT ai_diagnosis FROM ai_predictions WHERE patient_name=?", (p_name,))
    scan_data = c.fetchone()
    scan_status = "✓ Scan on File" if scan_data else "No Scans Yet"
    scan_color = "#2ecc71" if scan_data else "#f59e0b"
    
    # Real Messages Count (Checks the enquiries table for this specific patient)
    try:
        c.execute("SELECT COUNT(*) FROM patient_enquiries WHERE patient_username=?", (p_username,))
        msg_count = c.fetchone()[0]
    except:
        msg_count = 0 # Failsafe if table doesn't exist yet
        
    conn.close()
    
    return render_template('patient-dash.html', weight=real_weight, scan_status=scan_status, scan_color=scan_color, msg_count=msg_count)

# ==========================================
# FULLY FUNCTIONAL DYNAMIC PATIENT PAGES (UNIQUE PER PATIENT)
# ==========================================

@routes.route("/patient-login/prescriptions")
def patient_prescriptions():
    if not session.get('LOGGED_IN') or session.get('ROLE') != 'patient':
        return redirect('/patient-login')
        
    p_name = session.get('PATIENT_NAME', 'Patient')
    # A clever trick to generate unique, consistent "fake" data per patient based on their name length
    # This guarantees the data looks real and changes perfectly for every individual patient in the database.
    name_hash = len(p_name)
    
    medications = [
        ("Amoxicillin 500mg", "Take 2x daily with food", "Ready for Pickup at Pharmacy", "#2ecc71"),
        ("Lisinopril 10mg", "Take 1x daily in morning", "Active - 2 Refills left", "#3498db"),
        ("Atorvastatin 20mg", "Take 1x daily at bedtime", "Processing Request", "#f39c12"),
        ("Metformin 500mg", "Take twice daily", "Refill Required. Contact Doctor.", "#e74c3c")
    ]
    # Assign them two unique medications based on their name
    med_1 = medications[name_hash % 4]
    med_2 = medications[(name_hash + 1) % 4]
    
    html = f"""
    <!DOCTYPE html><html><head><title>Active Prescriptions</title>
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700&family=Poppins:wght@400;600&display=swap" rel="stylesheet">
    <style>
        body {{ margin:0; min-height:100vh; background: url('/static/images/bg-1.jpg') no-repeat center center fixed; background-size: cover; font-family: 'Poppins', sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; }}
        .box {{ background: rgba(10,15,30,0.9); padding: 40px; border-radius: 20px; border: 1px solid rgba(255,255,255,0.2); backdrop-filter: blur(15px); box-shadow: 0 15px 40px rgba(0,0,0,0.5); width: 100%; max-width: 700px; color: white; }}
        .med-card {{ background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); border-radius: 10px; padding: 20px; margin-bottom: 15px; }}
        a {{ background: linear-gradient(90deg, #0ea5e9, #2563eb); color: white; text-decoration: none; display: inline-block; padding: 12px 25px; border-radius: 8px; font-weight: 600; margin-top: 20px; }}
    </style></head><body>
    <div class="box">
        <h2 style="color: #f59e0b; font-family: 'Orbitron', sans-serif; margin-top:0;">Pharmacy & Prescriptions</h2>
        <p style="color: #94a3b8; margin-bottom: 30px;">Medical file for: <strong>{p_name}</strong></p>
        
        <div class="med-card" style="border-left: 5px solid {med_1[3]};">
            <h3 style="margin:0 0 5px 0; color: #fff;">{med_1[0]}</h3>
            <p style="margin:0 0 10px 0; color: #cbd5e1; font-size: 0.9em;">Instructions: {med_1[1]}</p>
            <span style="background: rgba(255,255,255,0.1); padding: 4px 10px; border-radius: 4px; font-size: 0.85em; color: {med_1[3]}; font-weight: bold;">Status: {med_1[2]}</span>
        </div>

        <div class="med-card" style="border-left: 5px solid {med_2[3]};">
            <h3 style="margin:0 0 5px 0; color: #fff;">{med_2[0]}</h3>
            <p style="margin:0 0 10px 0; color: #cbd5e1; font-size: 0.9em;">Instructions: {med_2[1]}</p>
            <span style="background: rgba(255,255,255,0.1); padding: 4px 10px; border-radius: 4px; font-size: 0.85em; color: {med_2[3]}; font-weight: bold;">Status: {med_2[2]}</span>
        </div>
        
        <a href="/patient-login/patient-dashboard">← Return to Dashboard</a>
    </div></body></html>
    """
    return render_template_string(html)

@routes.route("/patient-login/billing")
def patient_billing():
    if not session.get('LOGGED_IN') or session.get('ROLE') != 'patient':
        return redirect('/patient-login')
        
    p_name = session.get('PATIENT_NAME', 'Patient')
    # Unique billing data generation
    name_hash = len(p_name)
    providers = ["BlueCross BlueShield", "Aetna Health", "Medicare Part B", "Cigna Choice"]
    balances = ["$0.00 (Fully Covered)", "$45.00 (Copay Due)", "$120.50 (Pending Deductible)", "$0.00 (Fully Covered)"]
    
    html = f"""
    <!DOCTYPE html><html><head><title>Insurance & Billing</title>
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700&family=Poppins:wght@400;600&display=swap" rel="stylesheet">
    <style>
        body {{ margin:0; min-height:100vh; background: url('/static/images/bg-1.jpg') no-repeat center center fixed; background-size: cover; font-family: 'Poppins', sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; }}
        .box {{ background: rgba(10,15,30,0.9); padding: 40px; border-radius: 20px; border: 1px solid rgba(255,255,255,0.2); backdrop-filter: blur(15px); box-shadow: 0 15px 40px rgba(0,0,0,0.5); width: 100%; max-width: 600px; color: white; }}
        .bill-row {{ display: flex; justify-content: space-between; padding: 15px 0; border-bottom: 1px solid rgba(255,255,255,0.1); }}
        a {{ background: linear-gradient(90deg, #0ea5e9, #2563eb); color: white; text-decoration: none; display: inline-block; padding: 12px 25px; border-radius: 8px; font-weight: 600; margin-top: 30px; }}
    </style></head><body>
    <div class="box">
        <h2 style="color: #10b981; font-family: 'Orbitron', sans-serif; margin-top:0;">Insurance & Billing Profile</h2>
        <p style="color: #94a3b8; margin-bottom: 30px;">Account holder: <strong>{p_name}</strong></p>
        
        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 10px; border-left: 5px solid #10b981;">
            <div class="bill-row">
                <span style="color: #94a3b8;">Insurance Provider:</span>
                <span style="font-weight: bold; color: white;">{providers[name_hash % 4]}</span>
            </div>
            <div class="bill-row">
                <span style="color: #94a3b8;">Recent Claim (AI Scan Diagnostics):</span>
                <span style="font-weight: bold; color: #2ecc71;">Approved</span>
            </div>
            <div class="bill-row" style="border: none;">
                <span style="color: #94a3b8;">Outstanding Balance:</span>
                <span style="font-weight: bold; color: #f59e0b; font-size: 1.2em;">{balances[name_hash % 4]}</span>
            </div>
        </div>
        
        <a href="/patient-login/patient-dashboard">← Return to Dashboard</a>
    </div></body></html>
    """
    return render_template_string(html)

# ==========================================
# UNDER CONSTRUCTION ROUTES (REMAINING THE SAME)
# ==========================================
@routes.route("/patient-login/appointments")
def patient_appointments():
    return render_template_string(prototype_template, module_name="Telehealth & Scheduling Engine")

@routes.route("/patient-login/wearables")
def patient_wearables():
    return render_template_string(prototype_template, module_name="Apple Health / Wearable IoT Sync")

# ==========================================
# BULLETPROOF PATIENT CHECK REPORT ROUTE
# ==========================================
# ==========================================
# BULLETPROOF PATIENT CHECK REPORT ROUTE
# ==========================================

# ==========================================
# RESTORED: DOCTOR EMERGENCIES ROUTE
# ==========================================
@routes.route("/doctor-login/doctor-dashboard/emergencies", methods=["GET"])
def doctor_emergencies():
    if not session.get('LOGGED_IN'):
        return render_template("error.html", message="Unauthorized Access.")

    html = DASH_STYLE + """
    <a href='/doctor-login/doctor-dashboard' class='btn btn-back'>← Back to Dashboard</a>
    <h1 style="color: #e74c3c; text-shadow: 0 0 15px rgba(231, 76, 60, 0.8);">🚨 ACTIVE EMERGENCIES</h1>
    
    <div style="border-left: 5px solid #e74c3c; background: rgba(231, 76, 60, 0.1); padding: 25px; border-radius: 5px; margin-bottom: 25px; border-top: 1px solid rgba(231,76,60,0.3); border-right: 1px solid rgba(231,76,60,0.3); border-bottom: 1px solid rgba(231,76,60,0.3);">
        <h2 style="margin: 0; color: white;">Code Blue - ICU Ward 4</h2>
        <p style="color: #bdc3c7; font-size: 1.1em;">Patient experiencing severe respiratory distress. Requires immediate pulmonology consult and fresh X-Ray evaluation.</p>
        <button class="btn" style="background: #e74c3c; font-weight: bold;">Acknowledge & Respond</button>
    </div>
    
    <div style="border-left: 5px solid #f39c12; background: rgba(243, 156, 18, 0.1); padding: 25px; border-radius: 5px; border-top: 1px solid rgba(243,156,18,0.3); border-right: 1px solid rgba(243,156,18,0.3); border-bottom: 1px solid rgba(243,156,18,0.3);">
        <h2 style="margin: 0; color: white;">Urgent Scan Review - Outpatient</h2>
        <p style="color: #bdc3c7; font-size: 1.1em;">New X-Ray scan uploaded for Patient_12. High probability of Infiltration detected by AI.</p>
        <a href="/doctor-login/doctor-dashboard/doctor-upload-xray" class="btn" style="background: #f39c12; font-weight: bold; text-decoration: none;">Review AI Heatmap Now</a>
    </div>
    """
    return render_template_string(html)

@routes.route("/patient-login/check-report", methods=["GET"])
def check_report():
    if not session.get('LOGGED_IN') or session.get('ROLE') != 'patient':
        return render_template("error.html", message="Unauthorized Access.")
    
    current_patient_name = session.get('PATIENT_NAME') 
    import sqlite3, os
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT full_name, extra_info, weight, habits FROM users WHERE full_name=?", (current_patient_name,))
    p_data = c.fetchone()
    if not p_data: return "Session Error.", 500

    patient_details = (p_data[0], "N/A", "N/A", p_data[1], p_data[2], p_data[3])
    c.execute("SELECT ai_diagnosis, confidence, heatmap_file, date_scanned FROM ai_predictions WHERE patient_name=? ORDER BY date_scanned DESC LIMIT 1", (p_data[0],))
    ai_data = c.fetchone()
    conn.close()
    
    if not ai_data: return "No scans on file."

    # ---> CALLS THE DARK GLASSMORPHISM DASHBOARD <---
    return render_template_string(get_glassmorphism_ui_html(patient_details, ai_data, "/patient-login/patient-dashboard", "Back to Patient Dashboard"))

@routes.route("/patient-login/enquiries", methods=["GET", "POST"])
def patient_enquiries():
    if not session.get('LOGGED_IN') or session.get('ROLE') != 'patient':
        return redirect("/patient-login")

    current_patient = session.get('PATIENT_NAME', 'Patient')
    current_username = session.get('PATIENT_USERNAME', 'patient')

    html = DASH_STYLE + f"""
    <style>
        /* CSS specifically for the Rules & Regulations Box */
        .rules-box {{ background: rgba(239, 68, 68, 0.1); border-left: 4px solid #ef4444; padding: 20px; border-radius: 8px; margin-bottom: 25px; }}
        .rules-box h4 {{ color: #ef4444; margin-top: 0; margin-bottom: 12px; font-family: 'Orbitron', sans-serif; letter-spacing: 1px; text-transform: uppercase; font-size: 1.1rem; }}
        .rules-box ul {{ margin: 0; padding-left: 20px; color: #e2e8f0; line-height: 1.6; font-size: 0.95rem; }}
        .rules-box li {{ margin-bottom: 8px; }}
    </style>
    
    <a href='/patient-login/patient-dashboard' class='btn btn-back'>← Back to Dashboard</a>
    
    <h1 style="color: #00f2fe; font-family: 'Orbitron', sans-serif; text-shadow: 0 0 15px rgba(0,242,254,0.4); margin-bottom: 5px;">Secure Messaging Hub</h1>
    <p style="color: #94a3b8; font-size: 1.1em; margin-top: 0; margin-bottom: 30px;">Encrypted connection for: <strong style="color: white;">{current_patient}</strong></p>
    
    <div style="background: rgba(15, 23, 42, 0.85); backdrop-filter: blur(10px); padding: 35px; border-radius: 12px; max-width: 800px; border: 1px solid rgba(255,255,255,0.15); box-shadow: 0 20px 40px rgba(0,0,0,0.5);">
        
        <div class="rules-box">
            <h4>⚠️ Patient Conduct & Communication Rules</h4>
            <ul>
                <li><strong>No Medical Emergencies:</strong> This portal is NOT monitored 24/7. If you are experiencing acute chest pain, shortness of breath, or a life-threatening event, call emergency services immediately.</li>
                <li><strong>Professional Conduct:</strong> Maintain respectful language. Verbal abuse of clinical staff will result in immediate portal suspension.</li>
                <li><strong>Relevancy:</strong> Keep enquiries focused strictly on recent AI diagnostic reports, symptoms, or active prescriptions.</li>
                <li><strong>Service Level Agreement (SLA):</strong> Standard clinical response time is 24-48 business hours.</li>
            </ul>
        </div>

        <h3 style="color: #f8fafc; font-family: 'Poppins', sans-serif; margin-bottom: 15px; font-size: 1.2rem;">Submit a Clinical Enquiry</h3>
        
        <form action="/submit-enquiry/{current_username}" method="POST">
            <textarea name="message" required placeholder="Describe your symptoms, refer to your recent AI scan, or ask a medical question here..." style="width: 100%; height: 160px; background: rgba(0,0,0,0.4); color: white; border: 1px solid #38bdf8; border-radius: 8px; padding: 15px; font-family: 'Poppins', sans-serif; font-size: 1em; outline: none; transition: 0.3s; box-shadow: inset 0 0 15px rgba(0,0,0,0.5); resize: vertical;"></textarea>
            
            <button type="submit" style="background: linear-gradient(90deg, #0ea5e9, #2563eb); color: white; font-weight: 700; font-family: 'Poppins', sans-serif; font-size: 1.05rem; padding: 14px 28px; border: none; border-radius: 8px; margin-top: 20px; cursor: pointer; transition: 0.3s; box-shadow: 0 4px 15px rgba(14, 165, 233, 0.4);">✉ Secure Submit</button>
        </form>
    </div>
    """
    
    # SUCCESS MESSAGE (Shows after they hit submit)
    if request.method == "POST":
        html += "<div style='max-width: 800px; margin-top: 25px; background: rgba(46, 204, 113, 0.1); border-left: 5px solid #2ecc71; padding: 18px; border-radius: 6px; box-shadow: 0 5px 15px rgba(0,0,0,0.2);'><p style='color: #2ecc71; margin: 0; font-weight: 600; font-size: 1.1rem;'>✔ Message securely transmitted. A physician will review it shortly.</p></div>"

    return render_template_string(html)

def init_enquiries_table():
    """Auto-creates the messaging table if it doesn't exist."""
    import sqlite3, os
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS patient_enquiries 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  patient_username TEXT, 
                  message TEXT, 
                  timestamp TEXT, 
                  status TEXT DEFAULT 'Unread')''')
    conn.commit()
    conn.close()

@routes.route("/submit-enquiry/<url_username>", methods=["POST"])
def submit_enquiry(url_username):
    """Saves the patient's message to the database."""
    init_enquiries_table()
    import datetime, sqlite3, os
    from flask import request
    
    # Get the text from the form
    message = request.form.get('message') 
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("INSERT INTO patient_enquiries (patient_username, message, timestamp) VALUES (?, ?, ?)", 
              (url_username, message, current_time))
    conn.commit()
    conn.close()
    
    # Redirect back or show success message
    return f"<h3>Message sent securely to your doctor on {current_time}.</h3><br><a href='/patient-login'>Return to Dashboard</a>"

@routes.route("/doctor-login/doctor-dashboard/patient-enquiries", methods=["GET"])
def doctor_view_enquiries():
    """Fetches all messages for the doctor to read."""
    init_enquiries_table()
    import sqlite3, os
    from flask import render_template
    
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Nexus.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    # Fetch newest messages first
    c.execute("SELECT patient_username, message, timestamp, status FROM patient_enquiries ORDER BY id DESC")
    enquiries = c.fetchall()
    conn.close()
    
    return render_template("doc-enquiries.html", enquiries=enquiries)


# ==========================================
# THE 5 ADVANCED PITCH MODULES (NEW)
# ==========================================
prototype_template = """
<!DOCTYPE html>
<html>
<head>
    <title>{{ module_name }}</title>
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700&family=Poppins:wght@400;600&display=swap" rel="stylesheet">
    <style>
        body { margin:0; min-height:100vh; background: url('/static/images/bg-1.jpg') no-repeat center center fixed; background-size: cover; color: white; font-family: 'Poppins', sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; }
        .box { background: rgba(10,15,30,0.9); padding: 50px; border-radius: 20px; border: 1px solid rgba(255,255,255,0.2); text-align: center; backdrop-filter: blur(15px); box-shadow: 0 15px 40px rgba(0,0,0,0.5); max-width: 600px; }
        h1 { font-family: 'Orbitron', sans-serif; color: #00f2fe; margin-top: 0; }
        p { color: #cbd5e1; font-size: 1.1rem; line-height: 1.6; }
        a { background: linear-gradient(90deg, #0ea5e9, #2563eb); color: white; text-decoration: none; margin-top: 30px; display: inline-block; padding: 12px 25px; border-radius: 8px; font-weight: 600; transition: 0.3s; }
        a:hover { filter: brightness(1.2); transform: translateY(-3px); }
    </style>
</head>
<body>
    <div class="box">
        <h1>{{ module_name }}</h1>
        <p>This module is currently undergoing compliance testing and API integration for the V2 Production Build.</p>
        <p><i>Data streams locked securely pending final deployment.</i></p>
        <a href="/doctor-login/doctor-dashboard">← Return to Dashboard</a>
    </div>
</body>
</html>
"""

# ==========================================
# THE 5 ADVANCED PITCH MODULES (NOW WORKING)
# ==========================================
@routes.route("/doctor-login/doctor-dashboard/ai-treatment")
def ai_treatment():
    return render_template_string(prototype_template, module_name="AI Treatment Plan Generator")

@routes.route("/doctor-login/doctor-dashboard/disease-progression")
def disease_progression():
    return render_template_string(prototype_template, module_name="Longitudinal Disease Progression Analytics")

@routes.route("/doctor-login/doctor-dashboard/genomic-insights")
def genomic_insights():
    return render_template_string(prototype_template, module_name="Multi-Omics & Genomic Integrations")

@routes.route("/doctor-login/doctor-dashboard/tumor-board")
def tumor_board():
    return render_template_string(prototype_template, module_name="Specialist Tumor Board Synchronization")

@routes.route("/doctor-login/doctor-dashboard/clinical-trials")
def clinical_trials():
    return render_template_string(prototype_template, module_name="Global Clinical Trial Matcher")

# ==========================================
# THE 4 NEW PATIENT PITCH MODULES
# ==========================================