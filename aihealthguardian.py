
import os, sys, math, time, sqlite3, threading, datetime, logging, pickle
from io import BytesIO

try:
    import customtkinter as ctk
    CTK_AVAILABLE = True
    from tkinter import messagebox, Toplevel, Text  # Needed for popups/history window
except Exception:
    import tkinter as tk
    from tkinter import ttk, messagebox, Toplevel, Text
    CTK_AVAILABLE = False

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import openai
    OPENAI_INSTALLED = True
except Exception:
    OPENAI_INSTALLED = False

try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

try:
    import openpyxl
    OPENPYXL_AVAILABLE = True
except Exception:
    OPENPYXL_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("AIHealthGuardian")

MODEL_PATH = "hg_dt_model.pkl"
SCALER_PATH = "hg_scaler.pkl"
REGRESSION_PATH = "hg_reg.pkl"
DB_PATH = "hg_users.db"
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-4o-mini"

# -------------------------
# Database utils
# -------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )""")
    c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            timestamp TEXT,
            age INTEGER,
            weight REAL,
            height REAL,
            bmi REAL,
            sleep REAL,
            steps REAL,
            water REAL,
            stress REAL,
            smoker INTEGER,
            alcohol REAL,
            health_score INTEGER,
            risk_prob REAL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )""")
    conn.commit()
    conn.close()

def add_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
        conn.commit()
        uid = c.lastrowid
    except sqlite3.IntegrityError:
        uid = None
    conn.close()
    return uid

def validate_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id FROM users WHERE username=? AND password=?", (username, password))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None

def save_history(user_id, data_dict):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO history (user_id, timestamp, age, weight, height, bmi, sleep, steps, water, stress, smoker, alcohol, health_score, risk_prob)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        data_dict.get("timestamp"),
        data_dict.get("age"),
        data_dict.get("weight"),
        data_dict.get("height"),
        data_dict.get("bmi"),
        data_dict.get("sleep"),
        data_dict.get("steps"),
        data_dict.get("water"),
        data_dict.get("stress"),
        int(data_dict.get("smoker")),
        data_dict.get("alcohol"),
        int(data_dict.get("health_score")),
        float(data_dict.get("risk_prob"))
    ))
    conn.commit()
    conn.close()

def fetch_history(user_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT timestamp, age, weight, height, bmi, sleep, steps, water, stress, smoker, alcohol, health_score, risk_prob FROM history WHERE user_id=? ORDER BY id DESC", (user_id,))
    rows = c.fetchall()
    conn.close()
    cols = ["timestamp","age","weight","height","bmi","sleep","steps","water","stress","smoker","alcohol","health_score","risk_prob"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)

def export_history_to_excel(df, path):
    if not OPENPYXL_AVAILABLE:
        raise RuntimeError("openpyxl not available")
    df.to_excel(path, index=False)

# -------------------------
# Models 
# -------------------------
def generate_synthetic_data(n=4000, random_state=42):
    rng = np.random.RandomState(random_state)
    age = rng.randint(16, 80, n)
    bmi = np.clip(rng.normal(24, 4, n), 14, 45)
    sleep = np.clip(rng.normal(7, 1.2, n), 3, 12)
    steps = np.clip(rng.normal(6000, 3000, n), 0, 30000)
    water = np.clip(rng.normal(1.8, 0.6, n), 0.2, 6)
    stress = np.clip(rng.normal(4, 2, n), 0, 10)
    smoker = rng.binomial(1, 0.12, n)
    alcohol = rng.poisson(1, n)
    risk_cont = ((age - 20) * 0.02 + (bmi - 22) * 0.1 - (sleep - 7) * 0.2 -
                 (steps / 10000) * 0.8 - (water - 2) * 0.5 + (stress - 3) * 0.3 +
                 smoker * 1.5 + (alcohol - 1) * 0.2)
    risk_cont += rng.normal(0, 0.5, n)
    risk_label = (risk_cont > np.percentile(risk_cont, 72)).astype(int)
    df = pd.DataFrame({
        "age": age, "bmi": bmi, "sleep": sleep, "steps": steps, "water": water,
        "stress": stress, "smoker": smoker, "alcohol": alcohol,
        "risk": risk_label, "risk_cont": risk_cont
    })
    return df

def train_models(force=False):
    if force or not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(REGRESSION_PATH)):
        df = generate_synthetic_data()
        X = df[["age","bmi","sleep","steps","water","stress","smoker","alcohol"]]
        y = df["risk"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        dt = DecisionTreeClassifier(max_depth=7, random_state=42)
        dt.fit(X_train_s, y_train)
        reg = LinearRegression()
        reg.fit(X_train_s, df.loc[X_train.index, "risk_cont"])
        with open(MODEL_PATH, "wb") as f: pickle.dump(dt, f)
        with open(SCALER_PATH, "wb") as f: pickle.dump(scaler, f)
        with open(REGRESSION_PATH, "wb") as f: pickle.dump(reg, f)
    else:
        with open(MODEL_PATH, "rb") as f: dt = pickle.load(f)
        with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
        with open(REGRESSION_PATH, "rb") as f: reg = pickle.load(f)
    return dt, scaler, reg

# -------------------------
# Scoring & prediction
# -------------------------
def weighted_health_score(age, bmi, sleep, steps, water, stress, smoker, alcohol):
    score = 100
    # age penalty
    if age < 30:
        score += 2
    elif age < 45:
        score += 0
    else:
        score -= 3
    # BMI
    if bmi < 18.5: score -= 5
    elif bmi < 24.9: score += 5
    elif bmi < 29.9: score -= 2
    else: score -= 6
    # sleep
    if 7 <= sleep <= 9: score += 6
    elif 6 <= sleep < 7: score += 2
    else: score -= 4
    # steps
    if steps >= 10000: score += 6
    elif steps >= 5000: score += 2
    else: score -= 3
    # water
    if water >= 2: score += 3
    elif water >= 1.2: score += 1
    else: score -= 2
    # stress
    score -= int((stress - 3) * 1.5) if stress > 3 else 0
    # smoker & alcohol
    if smoker: score -= 8
    if alcohol >= 3: score -= 3
    # clamp
    return max(0, min(100, int(score)))

def ml_prediction_and_prob(dt, scaler, reg, features):
    X = np.array([[features["age"], features["bmi"], features["sleep"], features["steps"],
                   features["water"], features["stress"], int(features["smoker"]), features["alcohol"]]])
    Xs = scaler.transform(X)
    pred = dt.predict(Xs)[0]
    try:
        prob = dt.predict_proba(Xs)[0][1]
    except Exception:
        prob = float(reg.predict(Xs)[0])
        prob = max(0.0, min(1.0, prob/3.0))
    return int(pred), float(prob)

def forecast_scores_over_days(reg, scaler, base_features, days=30):
    X = np.array([[base_features["age"], base_features["bmi"], base_features["sleep"], base_features["steps"],
                   base_features["water"], base_features["stress"], int(base_features["smoker"]), base_features["alcohol"]]])
    Xs = scaler.transform(X)
    base_cont = reg.predict(Xs)[0]
    dates = []
    scores = []
    for d in range(days):
        cont = base_cont + np.sin(d/7.0)*0.05 + (np.random.RandomState(d).normal(0,0.05))
        s = int(max(0, min(100, 60 - cont*10 + 20)))
        dates.append((datetime.date.today() + datetime.timedelta(days=d)).isoformat())
        scores.append(s)
    return dates, scores

def generate_recommendations(features, risk_prob, health_score):
    recs = []
    if features["sleep"] < 7: recs.append("Aim for 7–9 hours of sleep nightly.")
    if features["steps"] < 5000: recs.append("Increase daily steps — target 7,000–10,000 gradually.")
    if features["water"] < 2: recs.append("Drink ~2 L water per day (adjust for activity).")
    if features["stress"] > 4: recs.append("Try short breathing exercises or mindfulness daily.")
    if features["smoker"]: recs.append("Seek smoking cessation support.")
    if features["bmi"] >= 30: recs.append("Consult a dietitian for weight management.")
    if risk_prob > 0.5 or health_score < 50: recs.append("Consult your healthcare provider for personalized advice.")
    return recs if recs else ["Maintain current healthy habits."]

def fallback_chat(user_msg):
    um = user_msg.lower()
    if "sleep" in um: return "Adults need 7-9 hrs sleep. Keep fixed bedtime."
    if "water" in um or "hydrate" in um: return "Drink ~1.8-2.5 L/day depending on activity."
    if "stress" in um: return "Try breathing exercises or short walks."
    if "bmi" in um: return "BMI = weight(kg)/(height(m)^2). Rough indicator; body composition matters too."
    if "exercise" in um or "workout" in um: return "Aim 150 min moderate activity/week + strength twice/week."
    return "I don't have a direct answer — ask about sleep, water, stress, BMI, or exercise."

def openai_chat(api_key, model, user_msg):
    if not OPENAI_INSTALLED or not api_key:
        raise RuntimeError("OpenAI not available")
    openai.api_key = api_key
    system = "You are a concise, helpful health assistant. Include disclaimer it is not a medical diagnosis."
    resp = openai.ChatCompletion.create(model=model, messages=[{"role":"system","content":system},{"role":"user","content":user_msg}], max_tokens=400, temperature=0.2)
    return resp.choices[0].message.content.strip()

def text_to_speech(text):
    if TTS_AVAILABLE:
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            logger.warning("TTS failed: %s", e)

def generate_pdf_report(path, username, features, health_score, risk_prob, recs, dates=None, scores=None):
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("reportlab not available")
    c = canvas.Canvas(path, pagesize=A4)
    width, height = A4
    y = height - 50
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, y, f"AI Health Guardian - Report for {username}")
    y -= 30
    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Generated: {datetime.datetime.now().isoformat()}")
    y -= 25
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Summary")
    y -= 18
    c.setFont("Helvetica", 10)
    c.drawString(60, y, f"Health score: {health_score} / 100")
    y -= 14
    c.drawString(60, y, f"Predicted risk probability (model): {risk_prob:.2f}")
    y -= 18
    c.drawString(50, y, "Input features:")
    y -= 14
    for k,v in features.items():
        c.drawString(60, y, f"{k}: {v}")
        y -= 12
    y -= 6
    c.drawString(50, y, "Recommendations:")
    y -= 14
    for r in recs:
        c.drawString(60, y, f"• {r}")
        y -= 12
        if y < 80:
            c.showPage()
            y = height - 50
    if dates and scores:
        c.showPage()
        y = height - 50
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, "30-day Score Forecast (sample)")
        y -= 20
        c.setFont("Helvetica", 10)
        for dt, sc in zip(dates[:30], scores[:30]):
            c.drawString(60, y, f"{dt}: {sc}")
            y -= 12
            if y < 80:
                c.showPage()
                y = height - 50
    c.save()

# -------------------------
# GUI App (login + main)
# -------------------------
class App:
    def __init__(self, root, dt_model, scaler, reg_model):
        self.root = root
        self.dt_model = dt_model
        self.scaler = scaler
        self.reg_model = reg_model
        self.user_id = None
        self.username = None
        self.root.geometry("900x650")
        self.login_frame()

    def login_frame(self):
        self.clear_root()
        if CTK_AVAILABLE:
            frame = ctk.CTkFrame(self.root, corner_radius=8)
            frame.pack(expand=True, padx=20, pady=20, fill="both")
            lbl = ctk.CTkLabel(frame, text="AI Health Guardian — Login", font=("Helvetica", 18))
            lbl.pack(pady=8)
            self.l_user = ctk.CTkEntry(frame, placeholder_text="username")
            self.l_user.pack(pady=6)
            self.l_pass = ctk.CTkEntry(frame, placeholder_text="password", show="*")
            self.l_pass.pack(pady=6)
            btnf = ctk.CTkFrame(frame)
            btnf.pack(pady=8)
            ctk.CTkButton(btnf, text="Login", command=self.do_login).pack(side="left", padx=8)
            ctk.CTkButton(btnf, text="Sign up", command=self.do_signup).pack(side="left", padx=8)
        else:
            frame = tk.Frame(self.root, padx=20, pady=20)
            frame.pack(expand=True, padx=20, pady=20, fill="both")
            lbl = tk.Label(frame, text="AI Health Guardian — Login", font=("Helvetica", 18))
            lbl.pack(pady=8)
            self.l_user = tk.Entry(frame)
            self.l_user.pack(pady=6)
            self.l_pass = tk.Entry(frame, show="*")
            self.l_pass.pack(pady=6)
            btnf = tk.Frame(frame)
            btnf.pack(pady=8)
            tk.Button(btnf, text="Login", command=self.do_login).pack(side="left", padx=8)
            tk.Button(btnf, text="Sign up", command=self.do_signup).pack(side="left", padx=8)

    def do_signup(self):
        user = self.l_user.get().strip()
        pwd = self.l_pass.get().strip()
        if not user or not pwd:
            messagebox.showwarning("Signup", "Provide username and password.")
            return
        uid = add_user(user, pwd)
        if uid:
            messagebox.showinfo("Signup", f"Account created for {user}. Please login.")
        else:
            messagebox.showerror("Signup", "Username already exists.")

    def do_login(self):
        user = self.l_user.get().strip()
        pwd = self.l_pass.get().strip()
        if not user or not pwd:
            messagebox.showwarning("Login", "Provide username and password.")
            return
        uid = validate_user(user, pwd)
        if uid:
            self.user_id = uid
            self.username = user
            self.main_frame()
        else:
            messagebox.showerror("Login", "Invalid credentials.")

    def main_frame(self):
        self.clear_root()
        if CTK_AVAILABLE:
            main = ctk.CTkFrame(self.root)
            main.pack(fill="both", expand=True, padx=8, pady=8)
            left = ctk.CTkFrame(main, width=420)
            left.pack(side="left", fill="y", padx=8, pady=8)
            right = ctk.CTkFrame(main)
            right.pack(side="right", fill="both", expand=True, padx=8, pady=8)
        else:
            main = tk.Frame(self.root)
            main.pack(fill="both", expand=True, padx=8, pady=8)
            left = tk.Frame(main, width=420)
            left.pack(side="left", fill="y", padx=8, pady=8)
            right = tk.Frame(main)
            right.pack(side="right", fill="both", expand=True, padx=8, pady=8)

        self.inputs = {}
        fields = [
            ("age", "Age (yrs)"), ("weight", "Weight (kg)"), ("height", "Height (cm)"),
            ("sleep", "Sleep (hrs)"), ("steps", "Steps/day"), ("water", "Water (L/day)"),
            ("stress", "Stress 0-10"), ("smoker", "Smoker? 0/1"), ("alcohol", "Alcohol units/day")
        ]
        for key, label in fields:
            if CTK_AVAILABLE:
                lbl = ctk.CTkLabel(left, text=label)
                lbl.pack(anchor="w", padx=6, pady=4)
                ent = ctk.CTkEntry(left)
                ent.pack(fill="x", padx=6)
            else:
                lbl = tk.Label(left, text=label)
                lbl.pack(anchor="w", padx=6, pady=4)
                ent = tk.Entry(left)
                ent.pack(fill="x", padx=6)
            self.inputs[key] = ent

        if CTK_AVAILABLE:
            btn_frame = ctk.CTkFrame(left)
            btn_frame.pack(fill="x", pady=8, padx=6)
            ctk.CTkButton(btn_frame, text="Compute & Save", command=self.compute_and_save).pack(side="left", padx=6)
            ctk.CTkButton(btn_frame, text="Export Excel", command=self.export_excel).pack(side="left", padx=6)
            ctk.CTkButton(btn_frame, text="Generate PDF", command=self.create_pdf).pack(side="left", padx=6)
            ctk.CTkButton(btn_frame, text="History", command=self.show_history).pack(side="left", padx=6)
        else:
            btn_frame = tk.Frame(left)
            btn_frame.pack(fill="x", pady=8, padx=6)
            tk.Button(btn_frame, text="Compute & Save", command=self.compute_and_save).pack(side="left", padx=6)
            tk.Button(btn_frame, text="Export Excel", command=self.export_excel).pack(side="left", padx=6)
            tk.Button(btn_frame, text="Generate PDF", command=self.create_pdf).pack(side="left", padx=6)
            tk.Button(btn_frame, text="History", command=self.show_history).pack(side="left", padx=6)

        if CTK_AVAILABLE:
            self.chat_display = ctk.CTkTextbox(right, height=150)
            self.chat_display.pack(fill="x", padx=6, pady=6)
            entry_frame = ctk.CTkFrame(right)
            entry_frame.pack(fill="x", padx=6)
            self.chat_entry = ctk.CTkEntry(entry_frame)
            self.chat_entry.pack(side="left", fill="x", expand=True, padx=6, pady=6)
            self.chat_entry.bind("<Return>", lambda e: self.on_send_chat())
            ctk.CTkButton(entry_frame, text="Send", command=self.on_send_chat).pack(side="right", padx=6)
        else:
            self.chat_display = Text(right, height=10, state="disabled")
            self.chat_display.pack(fill="x", padx=6, pady=6)
            entry_frame = tk.Frame(right)
            entry_frame.pack(fill="x", padx=6)
            self.chat_entry = tk.Entry(entry_frame)
            self.chat_entry.pack(side="left", fill="x", expand=True, padx=6, pady=6)
            self.chat_entry.bind("<Return>", lambda e: self.on_send_chat())
            tk.Button(entry_frame, text="Send", command=self.on_send_chat).pack(side="right", padx=6)

        fig = Figure(figsize=(5,3), dpi=90)
        self.ax = fig.add_subplot(111)
        self.ax.set_title("Forecast (after compute)")
        self.ax.set_xlabel("Date")
        self.ax.set_ylabel("Score")
        self.canvas = FigureCanvasTkAgg(fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

        if CTK_AVAILABLE:
            self.result_lbl = ctk.CTkLabel(right, text="Results will appear here.")
            self.result_lbl.pack(fill="x", padx=6, pady=6)
        else:
            self.result_lbl = tk.Label(right, text="Results will appear here.", anchor="w")
            self.result_lbl.pack(fill="x", padx=6, pady=6)

    def clear_root(self):
        for w in self.root.winfo_children():
            w.destroy()

    def on_send_chat(self):
        msg = self.chat_entry.get().strip()
        if not msg:
            return
        self.chat_entry.delete(0, "end")
        if CTK_AVAILABLE:
            self.chat_display.insert("end", f"You: {msg}\n")
            resp = fallback_chat(msg)
            try:
                if OPENAI_INSTALLED and OPENAI_KEY:
                    resp = openai_chat(OPENAI_KEY, OPENAI_MODEL, msg)
            except Exception:
                pass
            self.chat_display.insert("end", f"AI: {resp}\n\n")
            self.chat_display.see("end")
        else:
            self.chat_display.config(state="normal")
            self.chat_display.insert("end", f"You: {msg}\n")
            resp = fallback_chat(msg)
            try:
                if OPENAI_INSTALLED and OPENAI_KEY:
                    resp = openai_chat(OPENAI_KEY, OPENAI_MODEL, msg)
            except Exception:
                pass
            self.chat_display.insert("end", f"AI: {resp}\n\n")
            self.chat_display.config(state="disabled")
            self.chat_display.see("end")
        threading.Thread(target=text_to_speech, args=(resp,)).start()

    def compute_and_save(self):
        try:
            features = {}
            features["age"] = int(self.inputs["age"].get().strip())
            features["weight"] = float(self.inputs["weight"].get().strip())
            height_cm = float(self.inputs["height"].get().strip())
            features["height"] = height_cm
            h_m = height_cm / 100.0
            features["bmi"] = float(features["weight"]) / (h_m*h_m) if h_m > 0 else 0.0
            features["sleep"] = float(self.inputs["sleep"].get().strip())
            features["steps"] = float(self.inputs["steps"].get().strip())
            features["water"] = float(self.inputs["water"].get().strip())
            features["stress"] = float(self.inputs["stress"].get().strip())
            features["smoker"] = int(self.inputs["smoker"].get().strip())
            features["alcohol"] = float(self.inputs["alcohol"].get().strip())
        except Exception as e:
            messagebox.showerror("Input error", f"Check inputs: {e}")
            return

        health_score = weighted_health_score(features["age"], features["bmi"], features["sleep"], features["steps"], features["water"], features["stress"], features["smoker"], features["alcohol"])
        pred_label, risk_prob = ml_prediction_and_prob(self.dt_model, self.scaler, self.reg_model, features)
        recs = generate_recommendations(features, risk_prob, health_score)

        record = {
            "timestamp": datetime.datetime.now().isoformat(),
            "age": features["age"],
            "weight": features["weight"],
            "height": features["height"],
            "bmi": features["bmi"],
            "sleep": features["sleep"],
            "steps": features["steps"],
            "water": features["water"],
            "stress": features["stress"],
            "smoker": features["smoker"],
            "alcohol": features["alcohol"],
            "health_score": health_score,
            "risk_prob": risk_prob
        }
        save_history(self.user_id, record)

        txt = f"Health score: {health_score}/100  |  Model risk probability: {risk_prob:.2f}  |  ML label: {pred_label}\nRecommendations:\n- " + "\n- ".join(recs)
        if CTK_AVAILABLE:
            self.result_lbl.configure(text=txt)
        else:
            self.result_lbl.config(text=txt)

        dates, scores = forecast_scores_over_days(self.reg_model, self.scaler, features, days=30)
        self.ax.clear()
        self.ax.plot(dates, scores, marker="o")
        self.ax.set_xticks(dates[::6])
        self.ax.set_xticklabels(dates[::6], rotation=30, ha="right")
        self.ax.set_title("30-day Score Forecast")
        self.ax.set_ylabel("Score")
        self.canvas.draw()

        tts_text = f"Your health score is {health_score} out of 100. Estimated risk probability {risk_prob:.2f}."
        threading.Thread(target=text_to_speech, args=(tts_text,)).start()

    def show_history(self):
        df = fetch_history(self.user_id)
        if df.empty:
            messagebox.showinfo("History", "No history found.")
            return
        w = Toplevel(self.root)
        w.title("History")
        txt = Text(w, width=100, height=30)
        txt.pack(fill="both", expand=True)
        txt.insert("end", df.to_string(index=False))
        txt.configure(state="disabled")

    def export_excel(self):
        df = fetch_history(self.user_id)
        if df.empty:
            messagebox.showinfo("Export", "No history to export.")
            return
        path = f"history_{self.username}_{int(time.time())}.xlsx"
        try:
            export_history_to_excel(df, path)
            messagebox.showinfo("Export", f"Exported to {path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

    def create_pdf(self):
        df = fetch_history(self.user_id)
        if df.empty:
            messagebox.showinfo("PDF", "No data to generate PDF.")
            return
        latest = df.iloc[0].to_dict()
        features = {
            "age": int(latest["age"]), "bmi": float(latest["bmi"]), "sleep": float(latest["sleep"]),
            "steps": float(latest["steps"]), "water": float(latest["water"]), "stress": float(latest["stress"]),
            "smoker": int(latest["smoker"]), "alcohol": float(latest["alcohol"])
        }
        health_score = int(latest["health_score"])
        risk_prob = float(latest["risk_prob"])
        recs = generate_recommendations(features, risk_prob, health_score)
        dates, scores = forecast_scores_over_days(self.reg_model, self.scaler, features, days=30)
        path = f"report_{self.username}_{int(time.time())}.pdf"
        try:
            generate_pdf_report(path, self.username, features, health_score, risk_prob, recs, dates, scores)
            messagebox.showinfo("PDF", f"PDF report saved to {path}")
        except Exception as e:
            messagebox.showerror("PDF failed", str(e))

if __name__ == "__main__":
    init_db()
    DT_MODEL, SCALER, REG_MODEL = train_models()
    if CTK_AVAILABLE:
        root = ctk.CTk()
    else:
        root = tk.Tk()
    root.title("AI Personal Health Guardian - Typed Chat Version")
    app = App(root, DT_MODEL, SCALER, REG_MODEL)
    root.mainloop()
