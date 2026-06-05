'''
===============================================================================================
                        RESULT DISPLAY MODULE:
===============================================================================================
'''

'''
PURPOSE:
Display voting results clearly with graph.

WHAT THIS FILE DOES:
    ✔ Fetch votes from database
    ✔ Count votes per candidate
    ✔ Show total votes
    ✔ Display winner
    ✔ Show bar graph

UI FEATURES:
    ✔ Full screen window
    ✔ Clean result display
    ✔ Graph visualization
'''

# ------------------------------ IMPORT LIBRARIES -------------------------------------

import sqlite3
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import messagebox
from database import get_db_path


# ------------------------------ FETCH DATA -------------------------------------

def fetch_results():
    """
    Fetch vote counts from database
    """

    try:
        conn = sqlite3.connect(get_db_path())
        cursor = conn.cursor()

        cursor.execute("SELECT candidate, COUNT(*) FROM votes GROUP BY candidate")
        data = cursor.fetchall()

        conn.close()
        return data

    except Exception as e:
        messagebox.showerror("Error", str(e))
        return []


# ------------------------------ PROCESS RESULTS -------------------------------------

def process_results(data):
    """
    Convert raw DB data into usable format
    """

    candidates = []
    votes = []

    for row in data:
        candidates.append(row[0])
        votes.append(row[1])

    return candidates, votes


# ------------------------------ SHOW GRAPH -------------------------------------

def show_graph(candidates, votes, total_votes, winner):
    """
    Displays bar graph using matplotlib
    """

    plt.figure()

    plt.bar(candidates, votes)

    plt.title(f"Voting Results (Total Votes: {total_votes})")
    plt.xlabel("Candidates")
    plt.ylabel("Votes")

    plt.figtext(0.5, 0.01, f"Winner: {winner}", ha="center", fontsize=12)

    plt.show()


# ------------------------------ LOAD RESULTS -------------------------------------

data = fetch_results()

if len(data) == 0:
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo("Result", "No votes cast yet.")
    exit()

candidates, votes = process_results(data)

total_votes = sum(votes)
max_votes = max(votes)
winner = candidates[votes.index(max_votes)]


# ------------------------------ GUI DESIGN -------------------------------------

root = tk.Tk()
root.title("Voting Results")
root.state('zoomed')   # FULL SCREEN
root.configure(bg="#FFF3E0")


# ------------------------------ HEADING -------------------------------------

tk.Label(
    root,
    text="VOTING RESULTS",
    font=("Arial", 40, "bold"),
    bg="#FFF3E0",
    fg="#E65100"
).pack(pady=50)


# ------------------------------ RESULT FRAME -------------------------------------

frame = tk.Frame(root, bg="#FFF3E0")
frame.pack(pady=30)

for i in range(len(candidates)):
    tk.Label(
        frame,
        text=f"{candidates[i]} : {votes[i]} votes",
        font=("Arial", 24),
        bg="#FFF3E0"
    ).pack(pady=10)


# ------------------------------ TOTAL + WINNER -------------------------------------

tk.Label(
    root,
    text=f"Total Votes: {total_votes}",
    font=("Arial", 26, "bold"),
    bg="#FFF3E0"
).pack(pady=20)

tk.Label(
    root,
    text=f"Winner: {winner}",
    font=("Arial", 28, "bold"),
    fg="green",
    bg="#FFF3E0"
).pack(pady=20)


# ------------------------------ BUTTONS -------------------------------------

tk.Button(
    root,
    text="Show Graph",
    font=("Arial", 20),
    width=20,
    height=2,
    bg="#FB8C00",
    fg="white",
    command=lambda: show_graph(candidates, votes, total_votes, winner)
).pack(pady=30)

tk.Button(
    root,
    text="Close",
    font=("Arial", 18),
    width=15,
    height=2,
    bg="red",
    fg="white",
    command=root.destroy
).pack(pady=20)


root.mainloop()