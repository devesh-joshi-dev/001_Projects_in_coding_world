'''
===============================================================================================
                        ADMIN LOGIN MODULE (MULTI-ADMIN + 2FA):
===============================================================================================
'''

'''
PURPOSE:
This module handles secure admin login using:
    1. Username & Password (from database)
    2. Face Recognition (2nd factor)

WHAT THIS FILE DOES:
    ✔ Fetch admin credentials from database
    ✔ Verify password using hashing
    ✔ Perform face verification
    ✔ Redirect to admin dashboard after success
'''

# ------------------------------ IMPORT LIBRARIES -------------------------------------

import tkinter as tk
from tkinter import messagebox
import cv2
import os
import time
import subprocess
import sys
import hashlib
import sqlite3
from database import get_db_path, setup_database

# Ensure DB exists
setup_database()


# ------------------------------ HASH FUNCTION -------------------------------------

def hash_pass(p):
    return hashlib.sha256(p.encode()).hexdigest()


# ------------------------------ PATH SETUP -------------------------------------

base_path = os.path.dirname(__file__)
model_path = os.path.join(base_path, "model", "admin_trainer.yml")
data_path = os.path.join(base_path, "data")


# ------------------------------ FACE VERIFICATION -------------------------------------

def verify_admin_face(expected_face_id):
    """
    PURPOSE:
        Verify admin using face recognition
    """

    # -------- CHECK MODEL --------
    if not os.path.exists(model_path):
        messagebox.showerror("Error", "No trained model found!")
        return False

    # -------- LOAD MODEL --------
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        messagebox.showerror("Error", "Camera not working!")
        return False

    cam.set(3, 1280)
    cam.set(4, 720)

    face_detected_time = None
    start_time = time.time()

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=40)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 3)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            face = gray[y:y+h, x:x+w]

            try:
                predicted_id, confidence = recognizer.predict(face)

                # STRICT MATCH
                if confidence < 50 and predicted_id == expected_face_id:
                    if face_detected_time is None:
                        face_detected_time = time.time()

            except:
                pass

        cv2.imshow("Admin Face Verification", frame)

        # Confirm after 2 sec
        if face_detected_time and time.time() - face_detected_time > 2:
            cam.release()
            cv2.destroyAllWindows()
            return True

        # Timeout
        if time.time() - start_time > 15:
            break

        if cv2.waitKey(1) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()
    return False


# ------------------------------ LOGIN FUNCTION -------------------------------------

def login():
    """
    FLOW:
        Step 1 → Check username in DB
        Step 2 → Check password
        Step 3 → Face verification
        Step 4 → Open dashboard
    """

    username = entry_user.get()
    password = entry_pass.get()

    # -------- DB FETCH --------
    conn = sqlite3.connect(get_db_path())
    cursor = conn.cursor()

    cursor.execute("SELECT password, face_id FROM admins WHERE username=?", (username,))
    data = cursor.fetchone()

    conn.close()

    # -------- USER CHECK --------
    if data is None:
        messagebox.showerror("Error", "Admin not found")
        return

    db_password, face_id = data

    # -------- PASSWORD CHECK --------
    if hash_pass(password) != db_password:
        messagebox.showerror("Error", "Incorrect password")
        return

    messagebox.showinfo("Step 1", "Password verified\nNow verifying face...")

    # -------- FACE CHECK --------
    if verify_admin_face(face_id):

        messagebox.showinfo("Success", f"{username} login successful")

        root.destroy()

        subprocess.call([
            sys.executable,
            os.path.join(base_path, "admin_dashboard.py")
        ])

    else:
        messagebox.showerror("Error", "Face verification failed")


# ------------------------------ GUI DESIGN -------------------------------------

root = tk.Tk()
root.title("Admin Login")
root.state('zoomed')   # FULL SCREEN

# Background
root.configure(bg="#E3F2FD")

# Heading
tk.Label(
    root,
    text="Admin Login",
    font=("Arial", 40, "bold"),
    bg="#E3F2FD"
).pack(pady=80)

# Username
tk.Label(root, text="Username", font=("Arial", 20), bg="#E3F2FD").pack(pady=10)
entry_user = tk.Entry(root, font=("Arial", 20), width=25)
entry_user.pack(pady=10)

# Password
tk.Label(root, text="Password", font=("Arial", 20), bg="#E3F2FD").pack(pady=10)
entry_pass = tk.Entry(root, show="*", font=("Arial", 20), width=25)
entry_pass.pack(pady=10)

# Login Button (BIG)
tk.Button(
    root,
    text="Login",
    font=("Arial", 22),
    width=20,
    height=2,
    bg="#FF9800",
    fg="white",
    command=login
).pack(pady=40)

root.mainloop()