# SGCSC AI Platform Dashboard 🚀

An **AI-powered student analytics platform** built using Python and Streamlit.
This project integrates multiple Artificial Intelligence features to help coaching institutes improve student performance, engagement, and planning.

The dashboard provides tools for **course recommendations, dropout prediction, sentiment analysis, enrollment forecasting, and an AI chatbot**.

---

# 📌 Features

### 🎓 1. Course Recommendation System

Uses **Collaborative Filtering (SVD)** to recommend courses to students based on their ratings and preferences.

**Input**

* Student ID

**Output**

* Top recommended courses

---

### ⚠️ 2. Student Dropout Prediction

Predicts the probability that a student may drop out using a **Random Forest Machine Learning model**.

Features used:

* Attendance
* Grades
* Courses completed

The system also integrates **SHAP Explainable AI** to understand model predictions.

---

### 🤖 3. AI Student Support Chatbot

An AI chatbot powered by **OpenAI API** that answers student queries related to:

* Courses
* Admissions
* Coaching institute information

---

### 💬 4. Sentiment Analysis

Analyzes student feedback using **NLTK VADER Sentiment Analyzer**.

Example:

* Positive feedback
* Negative feedback
* Neutral feedback

---

### 📊 5. Enrollment Forecasting

Predicts future enrollments using **ARIMA Time Series Forecasting**.

This helps institutes plan:

* Batch sizes
* Faculty allocation
* Infrastructure

---

# 🛠️ Technologies Used

* **Python**
* **Streamlit** – Interactive dashboard
* **Pandas & NumPy** – Data processing
* **Scikit-learn** – Machine learning
* **SHAP** – Explainable AI
* **NLTK** – Sentiment analysis
* **Statsmodels (ARIMA)** – Time series forecasting
* **OpenAI API** – AI chatbot

---

# 📂 Project Structure

```
sgcsc_ai_dashboard/
│
├── app.py               # Main Streamlit dashboard
├── README.md            # Project documentation
└── requirements.txt     # Python dependencies
```

---

# ⚙️ Installation

### 1️⃣ Clone the repository

```
git clone https://github.com/your-username/sgcsc_ai_dashboard.git
cd sgcsc_ai_dashboard
```

### 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

or install manually

```
pip install streamlit pandas numpy scikit-learn shap nltk statsmodels openai
```

---

# 🔑 Setup OpenAI API Key

Set your API key as an environment variable.

### Windows (PowerShell)

```
setx OPENAI_API_KEY "your_api_key_here"
```

Restart the terminal after setting the key.

---

# ▶️ Run the Application

```
streamlit run app.py
```

The dashboard will open in your browser:

```
http://localhost:8501
```

---

# 📊 Example Dashboard Modules

The Streamlit dashboard includes:

* Course Recommendation System
* Student Dropout Prediction
* AI Student Chatbot
* Feedback Sentiment Analysis
* Enrollment Forecasting

---

# 🎯 Use Cases

This project can be used by:

* Coaching Institutes
* EdTech platforms
* Universities
* Student analytics systems

It helps institutions make **data-driven decisions** to improve student success.

---

# 🚀 Future Improvements

Possible future enhancements:

* Student performance analytics
* Interactive SHAP visualization
* AI-powered course roadmap
* Database integration
* Real-time student data pipeline

---

# 👨‍💻 Author
Soni Maurya

Developed as an **AI/ML project for student analytics and coaching institute platforms**.

If you found this project useful, consider ⭐ starring the repository.
