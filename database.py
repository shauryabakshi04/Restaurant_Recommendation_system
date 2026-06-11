import sqlite3
import pandas as pd

DB_NAME = "zomato.db"

def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)

def create_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS restaurants (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        city TEXT,
        rating REAL,
        cost INTEGER,
        cuisine TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS bookings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        restaurant TEXT,
        city TEXT,
        date TEXT,
        time TEXT,
        people INTEGER
    )
    """)

    conn.commit()
    conn.close()

# ---------------- USERS ----------------
def create_user(username, password):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO users (username, password) VALUES (?,?)", (username, password))
        conn.commit()
        return True
    except:
        return False
    finally:
        conn.close()

def login_user(username, password):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    res = cursor.fetchone()
    conn.close()
    return res is not None

# ---------------- DATA ----------------
def load_csv_to_db(csv_file):
    conn = get_connection()
    df = pd.read_csv(csv_file)

    df = df[["name", "location", "rate", "approx_cost(for two people)", "cuisines"]]
    df.columns = ["name", "city", "rating", "cost", "cuisine"]

    df["rating"] = df["rating"].astype(str).str.replace("/5", "", regex=False)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    df["cost"] = df["cost"].astype(str).str.replace(",", "", regex=False)
    df["cost"] = pd.to_numeric(df["cost"], errors="coerce")

    df = df.dropna()
    df.to_sql("restaurants", conn, if_exists="replace", index=False)
    conn.close()

def get_data():
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM restaurants", conn)
    conn.close()
    return df

# ---------------- BOOKINGS ----------------
def insert_booking(username, restaurant, city, date, time, people):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT COUNT(*) FROM bookings
    WHERE restaurant=? AND date=? AND time=?
    """, (restaurant, date, time))

    if cursor.fetchone()[0] >= 5:
        conn.close()
        return False

    cursor.execute("""
    INSERT INTO bookings (username, restaurant, city, date, time, people)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (username, restaurant, city, date, time, people))

    conn.commit()
    conn.close()
    return True

def get_user_bookings(username):
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM bookings WHERE username=?", conn, params=(username,))
    conn.close()
    return df

def get_slot_count(restaurant, date, time):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT COUNT(*) FROM bookings
    WHERE restaurant=? AND date=? AND time=?
    """, (restaurant, date, time))
    count = cursor.fetchone()[0]
    conn.close()
    return count