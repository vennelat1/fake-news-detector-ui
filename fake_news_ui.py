import tkinter as tk
from tkinter import scrolledtext
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Sample dataset (simple)
data = {
    "text": [
        "Government launches new policy",
        "Aliens landed in India yesterday",
        "Stock market hits record high",
        "Fake cure for cancer discovered"
    ],
    "label": [1, 0, 1, 0]  # 1 = Real, 0 = Fake
}

df = pd.DataFrame(data)

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
model = LogisticRegression()
model.fit(X, df["label"])

# Prediction function
def check_news():
    user_input = input_box.get("1.0", tk.END)
    transformed = vectorizer.transform([user_input])
    prediction = model.predict(transformed)[0]

    if prediction == 1:
        result_label.config(text="Result: REAL ✅")
    else:
        result_label.config(text="Result: FAKE ❌")

# UI
root = tk.Tk()
root.title("Fake News Detector")
root.geometry("500x400")

tk.Label(root, text="Enter News Text:").pack()

input_box = scrolledtext.ScrolledText(root, width=60, height=10)
input_box.pack()

tk.Button(root, text="Check", command=check_news).pack(pady=10)

result_label = tk.Label(root, text="")
result_label.pack()

root.mainloop()