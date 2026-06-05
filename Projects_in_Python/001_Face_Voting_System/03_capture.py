'''
===============================================================================================
                            FACE DATA COLLECTION MODULE:
===============================================================================================
'''

'''
PURPOSE:
Capture face images of voter using webcam.

WHAT THIS FILE DOES:
    1. Takes voter ID from GUI
    2. Validates ID (only integer allowed)
    3. Opens webcam
    4. Detects face
    5. Saves 20 face images
    6. Stores images in data folder
'''

# ------------------------------ IMPORT LIBRARIES -------------------------------------

import cv2
import os
import tkinter as tk
from tkinter import messagebox
import sys
import numpy as np
import time

# ------------------------ CHECKS IF PIC IS BLUR (IF SO DO NOT CONSIDER IT) -------------------------------

def is_blurry(img):
    return cv2.Laplacian(img, cv2.CV_64F).var() < 100

# ------------------------------ GET USER ID USING GUI -------------------------------------

def get_user_id():
    """
    This function opens a small GUI window
    to take voter ID input.
    """

    def submit():
        uid = entry.get()

        # -------- VALIDATION --------
        if uid == "":
            messagebox.showerror("Error", "Please enter User ID")
            return

        if not uid.isdigit():
            messagebox.showerror("Error", "User ID must be a number")
            return

        global face_id
        face_id = int(uid)

        root.destroy()

    root = tk.Tk()
    root.title("Enter Voter ID")
    root.geometry("300x150")

    tk.Label(root, text="Enter Voter ID:", font=("Arial", 12)).pack(pady=10)

    entry = tk.Entry(root)
    entry.pack(pady=5)

    tk.Button(root, text="Start Capture", command=submit).pack(pady=10)

    root.mainloop()


# Call function to get ID
if len(sys.argv) > 1:
    face_id = int(sys.argv[1])
else:
    get_user_id()


# ------------------------------ CREATE DATA FOLDER -------------------------------------

base_path = os.path.dirname(__file__)

if "admin" in sys.argv:
    data_path = os.path.join(base_path, "admin_data")
else:
    data_path = os.path.join(base_path, "data")

os.makedirs(data_path, exist_ok=True)


# ------------------------------ START CAMERA -------------------------------------

cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cam.isOpened():
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("Error", "Camera not working!")
    exit()

cam.set(3, 1280)
cam.set(4, 720)


# ------------------------------ LOAD FACE DETECTOR -------------------------------------

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# ------------------------------ INITIALIZE COUNTER -------------------------------------

count = 0


# ------------------------------ MAIN LOOP -------------------------------------

while True:

    ret, frame = cam.read()

    if not ret:
        print("Failed to capture image")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=3,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(frame, "Press SPACE to capture", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"Images Captured: {count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Face Capture", frame)

    key = cv2.waitKey(1)

    # ================= CAPTURE IMAGE =================
    if key == 32:

        if len(faces) == 0:
            print("No face detected! Try again.")
            continue

        for (x, y, w, h) in faces:

            x1 = max(0, x - 20)
            y1 = max(0, y - 20)
            x2 = x + w + 20
            y2 = y + h + 20

            face = frame[y1:y2, x1:x2]
            face = cv2.resize(face, (200, 200))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face = cv2.equalizeHist(face)

            if is_blurry(face):
                print("Blur image skipped")
                continue

            count += 1

            file_path = os.path.join(
                data_path,
                f"user.{face_id}.{count}.jpg"
            )

            try:
                cv2.imwrite(file_path, face)
                print("Saved:", file_path)
            except Exception as e:
                print("Error saving image:", e)

        # Stop after 20 images
        if count >= 20:
            cam.release()
            cv2.destroyAllWindows()
            break

    # ================= EXIT =================
    if key == 27:
        break


# ------------------------------ CLEANUP -------------------------------------

cam.release()
cv2.destroyAllWindows()
time.sleep(0.5)

root = tk.Tk()
root.withdraw()
messagebox.showinfo("Done", "Face data captured successfully!")

root.destroy()