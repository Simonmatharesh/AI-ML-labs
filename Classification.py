import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

# === Sample Gaming Dataset ===
data = {
    'Kills': [25, 10, 35, 5, 50, 3, 40, 8, 18, 32, 28, 6, 12, 45, 38, 15],
    'Deaths': [5, 15, 8, 20, 4, 25, 7, 22, 14, 6, 9, 18, 16, 5, 10, 19],
    'Assists': [10, 5, 12, 3, 15, 2, 14, 4, 6, 11, 9, 3, 5, 13, 12, 7],
    'Accuracy': [80, 45, 85, 40, 90, 35, 88, 42, 50, 82, 75, 38, 55, 89, 84, 48],
    'Headshots': [12, 3, 15, 1, 20, 0, 18, 2, 5, 14, 10, 1, 4, 19, 16, 3],
    'Pro_Player': ['Yes','No','Yes','No','Yes','No','Yes','No','No','Yes','Yes','No','No','Yes','Yes','No']
}
df = pd.DataFrame(data)

# Convert target variable
df['Pro_Player'] = df['Pro_Player'].replace({'Yes': 1, 'No': 0})

X = df.drop('Pro_Player', axis=1)
y = df['Pro_Player']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Find best K
error_rates = []
for k in range(1, 11):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    pred = knn.predict(X_test)
    error_rates.append(np.mean(pred != y_test))

best_k = error_rates.index(min(error_rates)) + 1
knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

report = classification_report(y_test, y_pred, target_names=["Casual Player", "Pro Player"])
acc = knn.score(X_test, y_test)

# === Save Plots ===
# Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.savefig("heatmap.png")
plt.close()

# Error vs K
plt.figure(figsize=(6,4))
plt.plot(range(1, 11), error_rates, marker='o')
plt.title("Error Rate vs K Value")
plt.xlabel("K")
plt.ylabel("Error Rate")
plt.savefig("error_vs_k.png")
plt.close()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Casual", "Pro"], yticklabels=["Casual", "Pro"])
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.close()

# === Tkinter GUI ===
root = tk.Tk()
root.title("🎮 Gaming KNN Classifier")
root.geometry("600x400")

lbl_title = tk.Label(root, text="Gaming KNN Classifier Results", font=("Arial", 16, "bold"))
lbl_title.pack(pady=10)

lbl_acc = tk.Label(root, text=f"🎯 Final Accuracy: {acc:.2f}", font=("Arial", 14))
lbl_acc.pack(pady=5)

txt_report = tk.Text(root, height=10, width=70)
txt_report.insert(tk.END, report)
txt_report.config(state="disabled")
txt_report.pack(pady=10)

def show_graphs():
    top = tk.Toplevel(root)
    top.title("📊 Graphs")
    top.geometry("700x500")
    
    imgs = ["heatmap.png", "error_vs_k.png", "confusion_matrix.png"]
    for i, img_path in enumerate(imgs):
        img = Image.open(img_path).resize((200, 150))
        img_tk = ImageTk.PhotoImage(img)
        lbl = tk.Label(top, image=img_tk)
        lbl.image = img_tk
        lbl.grid(row=0, column=i, padx=10, pady=10)

btn_graphs = tk.Button(root, text="📊 Show Graphs", command=show_graphs, font=("Arial", 12))
btn_graphs.pack(pady=10)

root.mainloop()
