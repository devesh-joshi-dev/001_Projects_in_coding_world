'''
===============================================================================================
                        CANDIDATE REGISTRATION MODULE:
===============================================================================================
'''

'''
PURPOSE:
This module allows admin to register candidates.

WHAT THIS FILE DOES:
    ✔ Takes candidate name
    ✔ Takes party name
    ✔ Validates inputs
    ✔ Stores data in database

UI FEATURES:
    ✔ Full screen layout
    ✔ Large input fields
    ✔ Big buttons
'''

# ------------------------------ IMPORT LIBRARIES -------------------------------------

import tkinter as tk
from tkinter import messagebox
import sqlite3
from database import get_db_path


# ------------------------------ REGISTER FUNCTION -------------------------------------

def register_candidate():
    """
    Handles candidate registration process
    """

    name = entry_name.get()
    party = entry_party.get()

    # -------- VALIDATION --------
    if name == "" or party == "":
        messagebox.showerror("Error", "Fill all fields")
        return

    try:
        conn = sqlite3.connect(get_db_path())
        cursor = conn.cursor()

        # -------- INSERT --------
        cursor.execute(
            "INSERT INTO candidates (name, party) VALUES (?, ?)",
            (name, party)
        )

        conn.commit()
        conn.close()

        messagebox.showinfo("Success", "Candidate Registered Successfully!")

        # Clear fields
        entry_name.delete(0, tk.END)
        entry_party.delete(0, tk.END)

    except Exception as e:
        messagebox.showerror("Error", str(e))


# ------------------------------ GUI DESIGN -------------------------------------

root = tk.Tk()
root.title("Register Candidate")
root.state('zoomed')   # FULL SCREEN

# Background
root.configure(bg="#E3F2FD")

# ------------------------------ HEADING -------------------------------------

tk.Label(
    root,
    text="CANDIDATE REGISTRATION",
    font=("Arial", 40, "bold"),
    bg="#E3F2FD",
    fg="#0D47A1"
).pack(pady=80)


# ------------------------------ INPUT FRAME -------------------------------------

frame = tk.Frame(root, bg="#E3F2FD")
frame.pack(pady=50)

# Candidate Name
tk.Label(
    frame,
    text="Candidate Name",
    font=("Arial", 22),
    bg="#E3F2FD"
).pack(pady=15)

entry_name = tk.Entry(frame, font=("Arial", 24), width=25)
entry_name.pack(pady=15)

# Party Name
tk.Label(
    frame,
    text="Party Name",
    font=("Arial", 22),
    bg="#E3F2FD"
).pack(pady=15)

entry_party = tk.Entry(frame, font=("Arial", 24), width=25)
entry_party.pack(pady=15)


# ------------------------------ BUTTONS -------------------------------------

tk.Button(
    frame,
    text="Register Candidate",
    font=("Arial", 22),
    width=25,
    height=2,
    bg="#1976D2",
    fg="white",
    command=register_candidate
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