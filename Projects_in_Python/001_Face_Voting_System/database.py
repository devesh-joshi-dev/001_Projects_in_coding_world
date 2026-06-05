'''
===============================================================================================
                                DATABASE MANAGEMENT MODULE:
===============================================================================================
'''

'''
PURPOSE:
This file handles ALL database operations of the system:
    1. Create database and required tables
    2. Store voters data
    3. Store admin data (multi admin support)
    4. Store candidates
    5. Store votes
    6. Prevent duplicate voting

WHAT THIS FILE DOES:
    ✔ Initializes database automatically
    ✔ Ensures tables exist before system starts
    ✔ Provides reusable functions
'''

import sqlite3
import os


# ------------------------------ GET DATABASE PATH -------------------------------------

def get_db_path():
    base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, "voting.db")


# ------------------------------ DATABASE SETUP -------------------------------------

def setup_database():

    conn = sqlite3.connect(get_db_path())
    cursor = conn.cursor()

    # VOTERS
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS voters (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        face_id INTEGER UNIQUE,
        has_voted INTEGER DEFAULT 0
    )
    """)

    # VOTES
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS votes (
        vote_id INTEGER PRIMARY KEY AUTOINCREMENT,
        voter_id INTEGER,
        candidate TEXT,
        FOREIGN KEY(voter_id) REFERENCES voters(id)
    )
    """)

    # CANDIDATES
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS candidates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        party TEXT
    )
    """)

    # ADMINS (NEW)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS admins (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT,
        face_id INTEGER UNIQUE
    )
    """)

    conn.commit()
    conn.close()


# ------------------------------ CHECK VOTER -------------------------------------

def check_voter(face_id):

    conn = sqlite3.connect(get_db_path())
    cursor = conn.cursor()

    cursor.execute("SELECT id, has_voted FROM voters WHERE face_id=?", (face_id,))
    result = cursor.fetchone()

    conn.close()
    return result


# ------------------------------ CAST VOTE -------------------------------------

def cast_vote(voter_id, candidate):

    conn = sqlite3.connect(get_db_path())
    cursor = conn.cursor()

    cursor.execute("SELECT has_voted FROM voters WHERE id=?", (voter_id,))
    row = cursor.fetchone()

    if row is None or row[0] == 1:
        conn.close()
        return False

    cursor.execute(
        "INSERT INTO votes (voter_id, candidate) VALUES (?, ?)",
        (voter_id, candidate)
    )

    cursor.execute(
        "UPDATE voters SET has_voted=1 WHERE id=?",
        (voter_id,)
    )

    conn.commit()
    conn.close()

    return True


# ------------------------------ GET CANDIDATES -------------------------------------

def get_candidates():

    conn = sqlite3.connect(get_db_path())
    cursor = conn.cursor()

    cursor.execute("SELECT name, party FROM candidates")
    data = cursor.fetchall()

    conn.close()
    return data