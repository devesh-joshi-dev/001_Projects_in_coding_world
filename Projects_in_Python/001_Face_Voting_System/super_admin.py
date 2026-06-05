'''
===============================================================================================
                                SUPER ADMIN MODULE:
===============================================================================================
'''

'''
PURPOSE:
This module allows a SUPER ADMIN to create multiple admins.

WHAT THIS FILE DOES:
    ✔ Password-based access (no face needed)
    ✔ Takes number of admins to create
    ✔ Takes username & password for each admin
    ✔ Captures face for each admin
    ✔ Stores admins in database
'''

import tkinter as tk
from tkinter import messagebox
import sqlite3
import hashlib
import subprocess
import sys
import os
from database import get_db_path

from database import get_db_path, setup_database

setup_database()

SUPER_ADMIN_PASSWORD = "12345"   # change if needed


# ------------------------------ HASH FUNCTION -------------------------------------

def hash_pass(p):
    return hashlib.sha256(p.encode()).hexdigest()


# ------------------------------ VERIFY SUPER ADMIN -------------------------------------

def verify():

    if entry_pass.get() != SUPER_ADMIN_PASSWORD:
        messagebox.showerror("Error", "Wrong Password")
        return

    login_window.destroy()
    open_admin_creator()


# ------------------------------ CREATE ADMINS WINDOW -------------------------------------

def open_admin_creator():

    def create_admins():
        try:
            count = int(entry_count.get())
        except:
            messagebox.showerror("Error", "Enter valid number")
            return

        for i in range(count):
            open_single_admin_window(i + 1)

    def open_single_admin_window(index):

        win = tk.Toplevel(root)
        win.title(f"Admin {index}")
        win.state('zoomed')

        tk.Label(win, text=f"Create Admin {index}", font=("Arial", 30, "bold")).pack(pady=40)

        tk.Label(win, text="Username", font=("Arial", 18)).pack(pady=10)
        user = tk.Entry(win, font=("Arial", 18), width=30)
        user.pack(pady=10)

        tk.Label(win, text="Password", font=("Arial", 18)).pack(pady=10)
        pwd = tk.Entry(win, font=("Arial", 18), show="*", width=30)
        pwd.pack(pady=10)

        def save():

            username = user.get()
            password = pwd.get()

            if username == "" or password == "":
                messagebox.showerror("Error", "Fill all fields")
                return

            conn = sqlite3.connect(get_db_path())
            cursor = conn.cursor()

            # auto face_id
            cursor.execute("SELECT COUNT(*) FROM admins")
            face_id = cursor.fetchone()[0] + 1

            cursor.execute(
                "INSERT INTO admins (username, password, face_id) VALUES (?, ?, ?)",
                (username, hash_pass(password), face_id)
            )

            conn.commit()
            conn.close()

            # -------- FACE CAPTURE --------
            base = os.path.dirname(__file__)
            subprocess.call([sys.executable, os.path.join(base, "03_capture.py"), str(face_id), "admin"])            
            subprocess.call([sys.executable, os.path.join(base, "04_train.py"), "admin"])
            messagebox.showinfo("Success", f"{username} created successfully")
            win.destroy()

        tk.Button(
            win,
            text="Save & Capture Face",
            font=("Arial", 18),
            width=25,
            height=2,
            bg="green",
            fg="white",
            command=save
        ).pack(pady=40)

    root = tk.Tk()
    root.title("Create Admins")
    root.state('zoomed')

    tk.Label(root, text="Enter Number of Admins", font=("Arial", 30, "bold")).pack(pady=50)

    entry_count = tk.Entry(root, font=("Arial", 20), width=10)
    entry_count.pack(pady=20)

    tk.Button(
        root,
        text="Create Admins",
        font=("Arial", 20),
        width=20,
        height=2,
        bg="blue",
        fg="white",
        command=create_admins
    ).pack(pady=30)

    root.mainloop()


# ------------------------------ LOGIN WINDOW -------------------------------------

login_window = tk.Tk()
login_window.title("Super Admin Login")
login_window.state('zoomed')

tk.Label(login_window, text="Super Admin Login", font=("Arial", 35, "bold")).pack(pady=80)

tk.Label(login_window, text="Enter Password", font=("Arial", 20)).pack(pady=10)

entry_pass = tk.Entry(login_window, show="*", font=("Arial", 20), width=20)
entry_pass.pack(pady=20)

tk.Button(
    login_window,
    text="Login",
    font=("Arial", 20),
    width=20,
    height=2,
    bg="black",
    fg="white",
    command=verify
).pack(pady=30)

login_window.mainloop()