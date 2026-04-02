import streamlit as st
import pandas as pd
import sqlite3
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor

# ---------------- DATABASE ----------------
conn = sqlite3.connect("clinic.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    age INTEGER,
    preference TEXT
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER,
    date TEXT,
    time_slot TEXT,
    status TEXT
)
""")

conn.commit()

# ---------------- DB FUNCTIONS ----------------
def add_patient(name, age, pref):
    cursor.execute("INSERT INTO patients (name, age, preference) VALUES (?, ?, ?)",
                   (name, age, pref))
    conn.commit()

def get_patients():
    return pd.read_sql("SELECT * FROM patients", conn)

def add_appointment(pid, date, slot):
    cursor.execute("INSERT INTO appointments (patient_id, date, time_slot, status) VALUES (?, ?, ?, ?)",
                   (pid, date, slot, "Booked"))
    conn.commit()

def get_appointments():
    return pd.read_sql("SELECT * FROM appointments", conn)

# ---------------- REINDEX FUNCTION ----------------
def reindex_patients():
    patients = pd.read_sql("SELECT * FROM patients ORDER BY id", conn)

    mapping = {}  # old_id -> new_id

    for new_id, row in enumerate(patients.itertuples(), start=1):
        old_id = row.id
        mapping[old_id] = new_id

    # Update patients table
    for old_id, new_id in mapping.items():
        cursor.execute("UPDATE patients SET id = ? WHERE id = ?", (new_id, old_id))

    # Update appointments table
    for old_id, new_id in mapping.items():
        cursor.execute("UPDATE appointments SET patient_id = ? WHERE patient_id = ?", (new_id, old_id))

    conn.commit()

# ---------------- DELETE FUNCTION ----------------
def delete_patient(pid):
    cursor.execute("DELETE FROM appointments WHERE patient_id = ?", (pid,))
    cursor.execute("DELETE FROM patients WHERE id = ?", (pid,))
    conn.commit()

    reindex_patients()

# ---------------- LOAD DATASET ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("medical dataset.csv")

    if "AppointmentDay" in df.columns:
        df['date'] = pd.to_datetime(df['AppointmentDay'])
    else:
        st.error("Dataset must contain 'AppointmentDay'")
        return pd.DataFrame()

    df['day'] = df['date'].dt.dayofweek
    df['hour'] = df['date'].dt.hour

    def get_slot(hour):
        if hour < 12:
            return "Morning"
        elif hour < 17:
            return "Afternoon"
        else:
            return "Evening"

    df['time_slot'] = df['hour'].apply(get_slot)

    return df

data = load_data()

# ---------------- ML MODEL ----------------
def train_model():
    if data.empty:
        return None

    df = data.copy()

    slot_map = {"Morning": 0, "Afternoon": 1, "Evening": 2}
    df['slot'] = df['time_slot'].map(slot_map)

    grouped = df.groupby(['day', 'slot']).size().reset_index(name='demand')

    X = grouped[['day', 'slot']]
    y = grouped['demand']

    model = RandomForestRegressor(n_estimators=100)
    model.fit(X, y)

    return model

model = train_model()

# ---------------- PREDICTION ----------------
def predict_demand(date):
    if model is None:
        return {"Morning": 1, "Afternoon": 1, "Evening": 1}

    day = datetime.strptime(date, "%Y-%m-%d").weekday()

    slot_map = {"Morning": 0, "Afternoon": 1, "Evening": 2}
    slots = ["Morning", "Afternoon", "Evening"]

    preds = {}
    for s in slots:
        preds[s] = round(model.predict([[day, slot_map[s]]])[0], 2)

    return preds

# ---------------- OPTIMIZATION ----------------
def optimize_slot(date, pref):
    preds = predict_demand(date)

    for slot in preds:
        if slot != pref:
            preds[slot] += 2

    best = min(preds, key=preds.get)
    return best, preds

# ---------------- UI ----------------
st.set_page_config(layout="wide")
st.title("🏥 Smart Clinic Appointment Scheduler")

menu = ["Register Patient", "Book Appointment", "Delete Patient", "Dashboard"]
choice = st.sidebar.selectbox("Menu", menu)

# ---------------- REGISTER ----------------
if choice == "Register Patient":
    st.header("Register Patient")

    name = st.text_input("Name")
    age = st.number_input("Age", 1, 120)
    pref = st.selectbox("Preferred Slot", ["Morning", "Afternoon", "Evening"])

    if st.button("Register"):
        if name:
            add_patient(name, age, pref)
            st.success("Patient Registered")
        else:
            st.warning("Enter name")

# ---------------- BOOK ----------------
elif choice == "Book Appointment":
    st.header("Book Appointment")

    patients = get_patients()

    if patients.empty:
        st.warning("No patients found")
    else:
        pid = st.selectbox(
            "Select Patient",
            patients['id'],
            format_func=lambda x: f"{x} - {patients[patients['id']==x]['name'].values[0]}"
        )

        patient = patients[patients['id'] == pid].iloc[0]
        date = st.date_input("Select Date")

        if st.button("Predict & Recommend"):
            best, preds = optimize_slot(str(date), patient['preference'])

            st.subheader("Predicted Demand")
            st.bar_chart(preds)

            st.success(f"Recommended Slot: {best}")

        slot = st.selectbox("Choose Slot", ["Morning", "Afternoon", "Evening"])

        if st.button("Confirm Booking"):
            add_appointment(pid, str(date), slot)
            st.success("Appointment Booked")

# ---------------- DELETE ----------------
elif choice == "Delete Patient":
    st.header("Delete Patient")

    patients = get_patients()

    if patients.empty:
        st.warning("No patients available")
    else:
        pid = st.selectbox(
            "Select Patient",
            patients['id'],
            format_func=lambda x: f"{x} - {patients[patients['id']==x]['name'].values[0]}"
        )

        st.warning("This will delete patient and reindex IDs")

        if st.button("Delete"):
            delete_patient(pid)
            st.success("Patient deleted and IDs updated")

# ---------------- DASHBOARD ----------------
elif choice == "Dashboard":
    st.header("Dashboard")

    st.subheader("Patients")
    st.dataframe(get_patients())

    st.subheader("Appointments")
    st.dataframe(get_appointments())

    if not data.empty:
        st.subheader("Historical Demand")
        st.bar_chart(data['time_slot'].value_counts())

        date = st.date_input("Predict Future Demand")
        preds = predict_demand(str(date))

        st.subheader("Predicted Demand")
        st.bar_chart(preds)