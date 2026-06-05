'''
===============================================================================================
                                FACE TRAINING MODULE:
===============================================================================================
'''

'''
PURPOSE:
Train the face recognition model using captured images.

WHAT THIS FILE DOES:
    1. Reads all images from data folder
    2. Extracts face IDs from file names
    3. Converts images into numerical arrays
    4. Trains LBPH face recognizer
    5. Saves trained model
'''

# ------------------------------ IMPORT LIBRARIES -------------------------------------

import cv2
import numpy as np
from PIL import Image
import os
import tkinter as tk
from tkinter import messagebox
import time
import sys


# ------------------------------ SET PATHS -------------------------------------

# Get current file path
base_path = os.path.dirname(__file__)

# Decide dataset + model
if len(sys.argv) > 1 and sys.argv[1] == "admin":
    data_path = os.path.join(base_path, "admin_data")
    model_file = os.path.join(base_path, "model", "admin_trainer.yml")
else:
    data_path = os.path.join(base_path, "data")
    model_file = os.path.join(base_path, "model", "trainer.yml")


# ------------------------------ CHECK DATA EXISTS -------------------------------------

# Check if data folder exists and has images
if not os.path.exists(data_path) or len(os.listdir(data_path)) == 0:
    print("No training data found! Please capture faces first.")
    exit()


# ------------------------------ CREATE RECOGNIZER -------------------------------------

# LBPH algorithm for face recognition
recognizer = cv2.face.LBPHFaceRecognizer_create()


# ------------------------------ PREPARE DATA -------------------------------------

faces = []   # To store face images
ids = []     # To store corresponding IDs

# Loop through all image files
for file in os.listdir(data_path):

    try:
        # Full image path
        image_path = os.path.join(data_path, file)

        # Skip non-image files
        if not file.endswith(".jpg"):
            continue

        # Open image and convert to grayscale
        img = Image.open(image_path).convert('L')
        img_np = np.array(img, 'uint8')

        # Extract ID from filename (format: user.ID.count.jpg)
        parts = file.split('.')

        if len(parts) < 3:
            continue   # skip invalid filename

        face_id = int(parts[1])   # MUST be integer

        # Store data
        faces.append(img_np)
        ids.append(face_id)

    except Exception as e:
        # Skip corrupted or invalid files
        print("Skipping file:", file, "Error:", e)
        continue


# ------------------------------ CHECK DATA VALID -------------------------------------

if len(faces) == 0:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("Error", "No valid images found!")
    exit()


# ------------------------------ TRAIN MODEL -------------------------------------

print("Training started...")

recognizer.train(faces, np.array(ids))


# ------------------------------ SAVE MODEL -------------------------------------

# Create model folder if not exists
os.makedirs(os.path.join(base_path, "model"), exist_ok=True)

# Save trained model
recognizer.save(model_file)


# ------------------------------ SUCCESS MESSAGE -------------------------------------

time.sleep(0.5)
print("Training completed successfully!")