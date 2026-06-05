'''
===============================================================================================
                                ADMIN DASHBOARD MODULE:
===============================================================================================
'''

'''
PURPOSE:
This module provides admin control panel after successful login.

WHAT THIS FILE DOES:
    ✔ Allows admin to register voters
    ✔ Allows admin to register candidates
    ✔ Allows admin to view results

UI FEATURES:
    ✔ Full screen layout
    ✔ Big buttons for easy use
    ✔ Clean and simple design
'''

# ------------------------------ IMPORT LIBRARIES -------------------------------------

import tkinter as tk
import subprocess
import sys
import os


# ------------------------------ PATH SETUP -------------------------------------

base_path = os.path.dirname(__file__)


# ------------------------------ BUTTON FUNCTIONS -------------------------------------

def open_voter():
    """
    Opens voter registration GUI
    """
    subprocess.call([
        sys.executable,
        os.path.join(base_path, "02_registration_gui.py")
    ])


def open_candidate():
    """
    Opens candidate registration GUI
    """
    subprocess.call([
        sys.executable,
        os.path.join(base_path, "candidate_gui.py")
    ])


def show_result():
    """
    Opens result GUI
    """
    subprocess.call([
        sys.executable,
        os.path.join(base_path, "result_gui.py")
    ])


# ------------------------------ GUI DESIGN -------------------------------------

root = tk.Tk()
root.title("Admin Dashboard")
root.state('zoomed')   # FULL SCREEN

# Background color
root.configure(bg="#F5F7FA")

# ------------------------------ HEADING -------------------------------------

tk.Label(
    root,
    text="ADMIN DASHBOARD",
    font=("Arial", 40, "bold"),
    bg="#F5F7FA",
    fg="#333"
).pack(pady=60)


# ------------------------------ BUTTON FRAME -------------------------------------

frame = tk.Frame(root, bg="#F5F7FA")
frame.pack(pady=50)


# ------------------------------ BUTTON STYLE -------------------------------------

btn_style = {
    "font": ("Arial", 20),
    "width": 25,
    "height": 2,
    "fg": "white"
}


# ------------------------------ BUTTONS -------------------------------------

tk.Button(
    frame,
    text="Register Voter",
    bg="#4CAF50",
    command=open_voter,
    **btn_style
).pack(pady=20)

tk.Button(
    frame,
    text="Register Candidate",
    bg="#2196F3",
    command=open_candidate,
    **btn_style
).pack(pady=20)

tk.Button(
    frame,
    text="Show Results",
    bg="#9C27B0",
    command=show_result,
    **btn_style
).pack(pady=20)


# ------------------------------ EXIT BUTTON -------------------------------------

tk.Button(
    root,
    text="Exit",
    font=("Arial", 18),
    width=15,
    height=2,
    bg="red",
    fg="white",
    command=root.destroy
).pack(pady=40)


root.mainloop()