import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

# === Sample Dataset: Hours studied vs Marks scored ===
data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [12, 25, 32, 40, 42, 55, 62, 70, 78, 85]
}
df = pd.DataFrame(data)

X = df[["Hours_Studied"]]
y = df["Marks"]

# Train Linear Regression model
model = LinearRegression()
model.fit(X, y)

# Predictions
y_pred = model.predict(X)

# Model parameters
slope = model.coef_[0]
intercept = model.intercept_
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)

# === Save regression plot ===
plt.figure(figsize=(6,4))
plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, y_pred, color="red", linewidth=2, label="Regression Line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.title("Simple Linear Regression")
plt.legend()
plt.savefig("regression_plot.png")
plt.close()

# === Tkinter GUI ===
root = tk.Tk()
root.title("📈 Simple Linear Regression Demo")
root.geometry("600x400")

lbl_title = tk.Label(root, text="Simple Linear Regression", font=("Arial", 16, "bold"))
lbl_title.pack(pady=10)

lbl_eq = tk.Label(root, text=f"Equation: Marks = {slope:.2f} * Hours + {intercept:.2f}", font=("Arial", 12))
lbl_eq.pack(pady=5)

lbl_r2 = tk.Label(root, text=f"R² Score: {r2:.2f}", font=("Arial", 12))
lbl_r2.pack(pady=5)

lbl_mse = tk.Label(root, text=f"Mean Squared Error: {mse:.2f}", font=("Arial", 12))
lbl_mse.pack(pady=5)

# Prediction input
frame_input = tk.Frame(root)
frame_input.pack(pady=10)

lbl_input = tk.Label(frame_input, text="Enter Hours Studied:", font=("Arial", 12))
lbl_input.grid(row=0, column=0, padx=5)

entry_hours = tk.Entry(frame_input, width=10)
entry_hours.grid(row=0, column=1, padx=5)

def predict_marks():
    try:
        hrs = float(entry_hours.get())
        pred = model.predict([[hrs]])[0]
        messagebox.showinfo("Prediction", f"📊 Predicted Marks = {pred:.2f}")
    except:
        messagebox.showerror("Error", "Please enter a valid number!")

btn_predict = tk.Button(root, text="Predict Marks", command=predict_marks, font=("Arial", 12))
btn_predict.pack(pady=5)

def show_graph():
    top = tk.Toplevel(root)
    top.title("📊 Regression Plot")
    img = Image.open("regression_plot.png").resize((500,350))
    img_tk = ImageTk.PhotoImage(img)
    lbl = tk.Label(top, image=img_tk)
    lbl.image = img_tk
    lbl.pack()

btn_graph = tk.Button(root, text="Show Regression Plot", command=show_graph, font=("Arial", 12))
btn_graph.pack(pady=10)

root.mainloop()
