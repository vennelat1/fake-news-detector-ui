# 🧠 Fake News Detector (AI-Based)

An AI-powered Fake News Detection system built using Python that analyzes news text and classifies it as **Real** or **Fake** using Natural Language Processing techniques.

---

## 📸 Screenshot

![App Screenshot](screenshot.png)

---

## 🚀 Features

- 🧠 AI-based text classification  
- 📊 Confidence score output  
- 🖥️ User-friendly GUI (Tkinter)  
- ⚡ Real-time analysis  
- 🔍 NLP using TF-IDF  
- 🤖 Logistic Regression model  

---

## 🧠 How It Works

- Converts input text into numerical features using **TF-IDF Vectorization**
- Uses a **Logistic Regression model** trained on sample data
- Predicts whether the news is **Real or Fake**
- Displays a **confidence score** based on probability

---

## 🖥️ Tech Stack

- Python  
- Scikit-learn  
- NLP (TF-IDF)  
- Tkinter  

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python fake_news_detector_ui.py
