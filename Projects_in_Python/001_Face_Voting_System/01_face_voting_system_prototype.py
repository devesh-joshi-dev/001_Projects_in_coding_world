'''
================================================================================================
                        FACE RECOGNITION BASED E-VOTING SYSTEM:
================================================================================================
'''

'''
AIM : To develop a Face Recognition Based Secure E-Voting System that allows users to cast their vote only once after successful face detection, ensuring basic security and preventing unauthorized or duplicate voting.

WHY WE ARE MAKING THIS: Traditional voting system faces many issues like; fake voting, duplicate voting, identity fraud and lack of security. So to tackle these issues we are making this system.

OBJECTIVES: 
    1. To implement face detection using OpenCV.
    2. To create a GUI based voting system.
    3. To allow voting only after face verification.
    4. To ensure one person can vote only once.
    5. To ensure a secure digital voting process.

WORKING OF THE SYSTEM: 
    1. ADMIN LOGIN : Admin logins to system and get access to registration portal.
    2. VOTER REGISTRATION: Admin registers voters, captures voter details (ID, Name, etc.) and store voter's fface data.
    3. DATABASE STORAGE: Voter information and face data are stored securely and each voter is marked as "NOT VOTED".
    4. VOTING PHASE START: System is activated for voting day and voters can access the system.
    5. FACE AUTHENTICATION: Camera scans voter's face and system verified identity.
    6. VOTING ELIGIBILITY CHECK: If voter is valid and not voted -> ALLOW else either not valid or already voted -> DENY ACCESS.
    7. VOTE CASTING: Voter selects candidate whome he would vote and vote is recorded.
    8. UPDATE STATUS: Voter's status update to "VOTED" hence it prevents multiple voting.
    9. RESULT STORAGE: All votes are stored in database and ready for result calculation.

FRONTEND USED: The frontend of the system is developed using Tkinter, a standard Python GUI Library.
    WORK: The frontend ensures a simple, user-friendly, and accessible voting interface.
    Provides components like:
        1. Buttons (Start Voting, Candidate Selection)
        2. Labels (Headings, Instructions)
        3. Message Boxes (Alerts, Confirmation)

BACKEND USED: The backend of the system is implemented using Python and its supporting libraries to handle the core functionality of the application.
    The backend manages: Face detection process, Voting logic, Validation of users and Ensuring one voter can vote only once. It acts as main processing unit of system.
    Backend Modules Used:
        1. cv2 (OpenCV) -> For face detection using camera
        2. Python (Core) -> For implementing system logic and control flow
        3. face_recognition -> For face matching (biometric authentication)
        4. sqlite3 -> For storing voter data and vote records

ONE LINE SUMMERY: The system includes admin-controlled voter registration, face-based authentication, and ensures that each registered voter can cast only one vote securely.
'''

'''
===============================================================================================
                                WORKING PROTOTYPE:
===============================================================================================
'''

# Importing Libraries and Modules:

import cv2
import time
import tkinter as tk
from tkinter import messagebox

# ----------------------- VOTING DATA (NO DATABASE AS ONLY PROTOTYPE) --------------------

# Dictionary to store vote count of candidates:
votes = {"Candidate A": 0, "Candidate B": 0}

# Variables to ensure one user can vote only once:
has_voted = False

# --------------------------------- VOTE FUNCTION ----------------------------------------

def vote(candidate, window):
    global has_voted

    # Check if user has already voted:
    if has_voted:
        messagebox.showwarning("WARNING", "YOU HAVE ALREADY VOTED!")
        return
    
    # Increment vote count of selected candidate:
    votes[candidate] += 1

    # Mark user as voted:
    has_voted = True

    # Show confirmation message:
    messagebox.showinfo("SUCCESS",f"YOU VOTED FOR {candidate}")

    # Close window after voting
    window.destroy()

# ------------------------------ FACE DETECTION FUNCTION -------------------------------------

def detect_face():

    # Acess default camera (0 = webcam):
    cap = cv2.VideoCapture(0)

    # Pre-trained model to check if there is face in image or not:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Set resolution
    cap.set(3, 1280) # width
    cap.set(4, 720) # height

    # Timer variable used to avoid freezing of screen while face detection:
    face_detected_time = None

    # Loop to continuously capture frames:
    while True:
        ret, frame = cap.read()

        # Checking if camera is working:
        if not ret:
            print("Camera not working!")
            break
        
        # Enhance brightness and contrast of frame for better detection:
        frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=30)

        # Convert to grayscale as face detection is way fast in and accurate in grayscale:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces:
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(100, 100))

        # Draw rectangle arround face so that user can see face is detected:
        for (x, y, w, h) in faces : 
            x = x - 20
            y = y - 20
            w = w + 40
            h = h + 40
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Display camera output:
        cv2.imshow("Face Detection", frame)

        # Face detection message:
        if len(faces) > 0:
            if face_detected_time is None:
                print("Face Detected!")
                face_detected_time = time.time()

        # Exit after 2 seconds without freezing:
        if face_detected_time is not None:
            if time.time() - face_detected_time > 2:
                break

        # Press 'q' to Manual Exit:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release camera and close window:
    cap.release()
    cv2.destroyAllWindows()

    # Return True to indicate face detection successful
    return True

# ------------------------------ OPENING VOTING WINDOW -------------------------------------

def open_window():

    # First perform face detection:
    if detect_face():

        # Create a new window for voting:
        voting_window = tk.Toplevel(root)
        voting_window.title("VOTING SYSTEM")
        voting_window.state('zoomed')

        # Heading Label:
        tk.Label(voting_window, text="Cast your Vote", font=("Arial", 30)).pack(pady=40)

        # Button for Candidate A
        tk.Button(voting_window, text="Candidate A", font=("Arial", 20), width=30, height=2, command=lambda: vote("Candidate A", voting_window)).pack(pady=20)

        # Button for Candidate B
        tk.Button(voting_window, text="Candidate B", font=("Arial", 20), width=30, height=2, command=lambda: vote("Candidate B", voting_window)).pack(pady=20)

# ----------------------------------- MAIN GUI ------------------------------------------

# Create Main window:
root = tk.Tk()
root.title("FACE VOTING SYSTEM")
root.state('zoomed')
root.configure(bg="#FBF2F2")

# Heading label:
tk.Label(root, text="Face ID Voting System", font=("Arial", 30, "bold")).pack(pady=50)

# Button to start voting process:
tk.Button(root, text="Start Voting", font=("Arial", 18, "bold"), width=20, height=2, command=open_window).pack(pady=20)

# Run the GUI loop:
root.mainloop()
