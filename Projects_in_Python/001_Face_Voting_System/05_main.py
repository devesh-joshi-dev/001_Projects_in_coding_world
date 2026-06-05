'''
===============================================================================================
                    FACE RECOGNITION BASED E-VOTING SYSTEM (MAIN MODULE):
===============================================================================================
'''

'''
PURPOSE:
This is the main execution file of the system.

WHAT THIS FILE DOES:
    ✔ Provides main portal (Admin / Voting)
    ✔ Handles voter authentication:
            - ID input
            - Face recognition
    ✔ Verifies both match
    ✔ Prevents duplicate voting
    ✔ Shows candidate list dynamically

UI FEATURES:
    ✔ Full screen interface
    ✔ Large buttons
    ✔ Clean modern design
'''

# ------------------------------ IMPORT LIBRARIES -------------------------------------

import cv2
import time
import tkinter as tk
from tkinter import messagebox
import os
import subprocess
import sys
import sqlite3

from database import setup_database, check_voter, cast_vote, get_db_path

# Ensure DB exists
setup_database()


# ------------------------------ LOAD FACE MODEL -------------------------------------

recognizer = cv2.face.LBPHFaceRecognizer_create()

base_path = os.path.dirname(__file__)
model_path = os.path.join(base_path, "model", "trainer.yml")

# -------- CHECK MODEL --------
if os.path.exists(model_path):
    recognizer.read(model_path)
else:
    temp_root = tk.Tk()
    temp_root.withdraw()

    messagebox.showinfo("Setup Required", "No trained model found.\nRegister voters first.")

    subprocess.call([
        sys.executable,
        os.path.join(base_path, "admin_panel.py")
    ])

    sys.exit()


# ------------------------------ FACE DETECTOR -------------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


# ------------------------------ FACE RECOGNITION -------------------------------------

def recognize_face():
    """
    Detect and recognize face using webcam
    """

    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        messagebox.showerror("Error", "Camera not working!")
        return None

    cam.set(3, 1280)
    cam.set(4, 720)

    face_detected_time = None
    recognized_id = None
    start_time = time.time()

    while True:
        ret, frame = cam.read()

        if not ret:
            break

        frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=40)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.2, 4)

        for (x, y, w, h) in faces:

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            face = gray[y:y+h, x:x+w]

            try:
                face_id, confidence = recognizer.predict(face)

                if confidence < 70:
                    recognized_id = face_id

                    if face_detected_time is None:
                        face_detected_time = time.time()

            except:
                pass

        cv2.imshow("Face Recognition", frame)

        if face_detected_time and time.time() - face_detected_time > 2:
            cam.release()
            cv2.destroyAllWindows()
            return recognized_id

        if time.time() - start_time > 15:
            break

        if cv2.waitKey(1) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()
    return None


# ------------------------------ GET VOTER ID -------------------------------------

def get_voter_id():

    temp = tk.Toplevel(root)
    temp.title("Enter Voter ID")
    temp.geometry("400x200")

    tk.Label(temp, text="Enter Voter ID", font=("Arial", 18)).pack(pady=20)

    entry = tk.Entry(temp, font=("Arial", 18))
    entry.pack(pady=10)

    result = {"id": None}

    def submit():
        val = entry.get()

        if not val.isdigit():
            messagebox.showerror("Error", "Invalid ID")
            return

        result["id"] = int(val)
        temp.destroy()

    tk.Button(temp, text="Submit", font=("Arial", 16), command=submit).pack(pady=20)

    root.wait_window(temp)

    return result["id"]


# ------------------------------ VOTE FUNCTION -------------------------------------

def vote(candidate, window, voter_id):

    success = cast_vote(voter_id, candidate)

    if not success:
        messagebox.showwarning("Warning", "You already voted!")
        return

    messagebox.showinfo("Success", f"Vote casted for {candidate}")
    window.destroy()


# ------------------------------ START VOTING -------------------------------------

def start_voting():

    entered_id = get_voter_id()

    if entered_id is None:
        return

    face_id = recognize_face()

    print("Entered ID:", entered_id)
    print("Recognized Face ID:", face_id)

    if face_id is None:
        messagebox.showerror("Error", "Face not recognized")
        return

    if face_id != entered_id:
        messagebox.showerror("Error", "ID and Face do not match!")
        return

    result = check_voter(face_id)

    if result is None:
        messagebox.showerror("Error", "Voter not registered")
        return

    voter_id, has_voted = result

    if has_voted == 1:
        messagebox.showwarning("Warning", "You already voted!")
        return

    # -------- VOTING WINDOW --------
    voting_window = tk.Toplevel(root)
    voting_window.state('zoomed')
    voting_window.configure(bg="#F0F4F8")

    tk.Label(
        voting_window,
        text="Cast Your Vote",
        font=("Arial", 35, "bold"),
        bg="#F0F4F8"
    ).pack(pady=50)

    conn = sqlite3.connect(get_db_path())
    cursor = conn.cursor()

    cursor.execute("SELECT name, party FROM candidates")
    candidates = cursor.fetchall()

    conn.close()

    if len(candidates) == 0:
        messagebox.showerror("Error", "No candidates available")
        voting_window.destroy()
        return

    for name, party in candidates:
        tk.Button(
            voting_window,
            text=f"{name} ({party})",
            font=("Arial", 22),
            width=25,
            height=2,
            command=lambda c=name: vote(c, voting_window, voter_id)
        ).pack(pady=15)


# ------------------------------ ADMIN PANEL -------------------------------------

def open_admin():
    subprocess.call([
        sys.executable,
        os.path.join(base_path, "admin_panel.py")
    ])


# ------------------------------ MAIN GUI -------------------------------------

root = tk.Tk()
root.title("AI Face Voting System")
root.state('zoomed')   # FULL SCREEN
root.configure(bg="#E3F2FD")

# Heading
tk.Label(
    root,
    text="AI FACE VOTING SYSTEM",
    font=("Arial", 40, "bold"),
    bg="#E3F2FD",
    fg="#0D47A1"
).pack(pady=80)

# Admin Button
tk.Button(
    root,
    text="Admin Portal",
    font=("Arial", 24),
    width=20,
    height=2,
    bg="#FF9800",
    fg="white",
    command=open_admin
).pack(pady=30)

# Voting Button
tk.Button(
    root,
    text="Start Voting",
    font=("Arial", 24),
    width=20,
    height=2,
    bg="#4CAF50",
    fg="white",
    command=start_voting
).pack(pady=30)

root.mainloop()