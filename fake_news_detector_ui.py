# Fake News Detector (AI-Based with GUI)

import tkinter as tk
from tkinter import messagebox
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# -------- Sample Dataset (Replace with Kaggle dataset for better accuracy) --------
texts = [
    "Government confirms new policy for education reform",
    "Breaking: Celebrity caught in fake scandal shocking truth",
    "Scientists discover new method for cancer treatment",
    "You won't believe what happened next click now",
    "Official report shows economic growth increase",
    "This miracle cure doctors don't want you to know"
]

labels = [1, 0, 1, 0, 1, 0]  # 1 = Real, 0 = Fake

# -------- Train Model --------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

# -------- Prediction Function --------
def predict_news():
    user_input = text_box.get("1.0", tk.END).strip()

    if not user_input:
        messagebox.showwarning("Input Error", "Please enter some text")
        return

    transformed = vectorizer.transform([user_input])
    prediction = model.predict(transformed)[0]
    probability = model.predict_proba(transformed)[0]

    confidence = max(probability) * 100

    if prediction == 1:
        result = f"🟢 REAL NEWS\nConfidence: {confidence:.2f}%"
        result_label.config(fg="green")
    else:
        result = f"🔴 FAKE NEWS\nConfidence: {confidence:.2f}%"
        result_label.config(fg="red")

    result_label.config(text=result)

# -------- GUI --------
root = tk.Tk()
root.title("AI Fake News Detector")
root.geometry("600x400")
root.configure(bg="#0d1117")

# Title
label = tk.Label(root, text="Fake News Detector", font=("Arial", 18), fg="white", bg="#0d1117")
label.pack(pady=10)

# Text Box
text_box = tk.Text(root, height=10, width=60, bg="#161b22", fg="white")
text_box.pack(pady=10)

# Predict Button
predict_btn = tk.Button(root, text="Analyze", command=predict_news, bg="#238636", fg="white")
predict_btn.pack(pady=5)

# Result Label
result_label = tk.Label(root, text="Result will appear here", font=("Arial", 14), bg="#0d1117")
result_label.pack(pady=20)

root.mainloop()
