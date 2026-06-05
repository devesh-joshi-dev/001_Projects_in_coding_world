'''
===============================================================================================
                        VOTER REGISTRATION MODULE (ADMIN CONTROLLED):
===============================================================================================
'''

'''
PURPOSE:
This module allows admin to register new voters.

WHAT THIS FILE DOES:
    ✔ Takes voter ID
    ✔ Validates input
    ✔ Prevents duplicate voter
    ✔ Stores in database
    ✔ Captures face
    ✔ Trains model automatically

UI FEATURES:
    ✔ Full screen layout
    ✔ Large input fields
    ✔ Big buttons
'''

# ------------------------------ IMPORT LIBRARIES -------------------------------------

import tkinter as tk
from tkinter import messagebox
import sqlite3
import subprocess
import sys
import os
from database import setup_database, get_db_path

# Ensure DB ready
setup_database()


# ------------------------------ REGISTER FUNCTION -------------------------------------

def register_voter():
    """
    FULL FLOW:
        Step 1 → Get input
        Step 2 → Validate
        Step 3 → Check duplicate
        Step 4 → Insert DB
        Step 5 → Capture face
        Step 6 → Train model
    """

    voter_id = entry_id.get()

    # -------- VALIDATION --------
    if voter_id == "":
        messagebox.showerror("Error", "Please enter Voter ID")
        return

    if not voter_id.isdigit():
        messagebox.showerror("Error", "Voter ID must be numeric")
        return

    voter_id = int(voter_id)

    try:
        conn = sqlite3.connect(get_db_path())
        cursor = conn.cursor()

        # -------- DUPLICATE CHECK --------
        cursor.execute("SELECT * FROM voters WHERE face_id=?", (voter_id,))
        if cursor.fetchone():
            messagebox.showerror("Error", "Voter already exists")
            conn.close()
            return

        # -------- INSERT --------
        cursor.execute(
            "INSERT INTO voters (face_id, has_voted) VALUES (?, 0)",
            (voter_id,)
        )

        conn.commit()
        conn.close()

        messagebox.showinfo("Success", "Voter Registered!\nCapturing face...")

        # -------- FACE CAPTURE --------
        base = os.path.dirname(__file__)
        subprocess.call([sys.executable, os.path.join(base, "03_capture.py"), str(voter_id)])

        # -------- TRAIN MODEL --------
        subprocess.call([sys.executable, os.path.join(base, "04_train.py")])

        messagebox.showinfo("Done", "Registration + Training Completed!")

        entry_id.delete(0, tk.END)

    except Exception as e:
        messagebox.showerror("Error", str(e))


# ------------------------------ GUI DESIGN -------------------------------------

root = tk.Tk()
root.title("Register Voter")
root.state('zoomed')   # FULL SCREEN

# Background
root.configure(bg="#E8F5E9")

# ------------------------------ HEADING -------------------------------------

tk.Label(
    root,
    text="VOTER REGISTRATION",
    font=("Arial", 40, "bold"),
    bg="#E8F5E9",
    fg="#1B5E20"
).pack(pady=80)


# ------------------------------ INPUT FRAME -------------------------------------

frame = tk.Frame(root, bg="#E8F5E9")
frame.pack(pady=50)

tk.Label(
    frame,
    text="Enter Voter ID (Numbers Only)",
    font=("Arial", 22),
    bg="#E8F5E9"
).pack(pady=20)

entry_id = tk.Entry(frame, font=("Arial", 24), width=20)
entry_id.pack(pady=20)


# ------------------------------ BUTTON -------------------------------------

tk.Button(
    frame,
    text="Register & Capture Face",
    font=("Arial", 22),
    width=25,
    height=2,
    bg="#2E7D32",
    fg="white",
    command=register_voter
).pack(pady=40)


# ------------------------------ BACK BUTTON -------------------------------------

tk.Button(
    root,
    text="Back",
    font=("Arial", 18),
    width=15,
    height=2,
    bg="red",
    fg="white",
    command=root.destroy
).pack(pady=40)


root.mainloop()