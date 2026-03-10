
# SGCSC AI Platform - All Features + Streamlit Dashboard 

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import shap
from openai import OpenAI
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from statsmodels.tsa.arima.model import ARIMA
import os

# Download sentiment model
nltk.download('vader_lexicon', quiet=True)

# OpenAI Client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------------------------------------------------
# Feature 1: Course Recommendation
# ---------------------------------------------------

def recommend_courses(student_id, data_df):

    utility_matrix = data_df.pivot(
        index='student_id',
        columns='course_id',
        values='rating'
    ).fillna(0)

    svd = TruncatedSVD(n_components=2)

    matrix_reduced = svd.fit_transform(utility_matrix)

    predicted = np.dot(matrix_reduced, svd.components_)

    student_idx = utility_matrix.index.get_loc(student_id) if student_id in utility_matrix.index else 0

    preds = predicted[student_idx]

    recommendations = sorted(
        range(len(preds)),
        key=lambda i: preds[i],
        reverse=True
    )[:3]

    course_ids = utility_matrix.columns[recommendations]

    return list(course_ids)


# ---------------------------------------------------
# Feature 2: Dropout Prediction
# ---------------------------------------------------

class DropoutPredictor:

    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100)
        self.explainer = None

    def train(self, X, y):

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2
        )

        self.model.fit(X_train, y_train)

        self.explainer = shap.TreeExplainer(self.model)

        preds = self.model.predict(X_test)

        st.write("Model Accuracy:", accuracy_score(y_test, preds))
        

    def predict(self, new_student):

        pred_prob = self.model.predict_proba(new_student)[0][1]

        shap_values = self.explainer.shap_values(new_student)

        #if isinstance(shap_values, list):
        if len(shap_values) > 1:
            shap_vals = shap_values[1]
        else:
            shap_vals = shap_values[0]

        return pred_prob, shap_val


# ---------------------------------------------------
# Feature 3: AI Chatbot
# ---------------------------------------------------

def get_chatbot_response(query):

    response = client.chat.completions.create(

        model="gpt-4o-mini",

        messages=[
            {"role": "system", "content": "You are an AI assistant for SGCSC coaching institute."},
            {"role": "user", "content": query}
        ]
    )

    return response.choices[0].message.content


# ---------------------------------------------------
# Feature 4: Sentiment Analysis
# ---------------------------------------------------

def analyze_sentiment(feedback):

    sia = SentimentIntensityAnalyzer()

    score = sia.polarity_scores(feedback)['compound']

    return score


# ---------------------------------------------------
# Feature 5: Enrollment Forecast
# ---------------------------------------------------

def forecast_enrollments(data):

    model = ARIMA(data, order=(1,1,1))

    model_fit = model.fit()

    forecast = model_fit.forecast(steps=3)

    return forecast


# ---------------------------------------------------
# STREAMLIT DASHBOARD
# ---------------------------------------------------

st.title("SGCSC AI Platform Dashboard")

menu = st.sidebar.selectbox(
    "Select Feature",
    [
        "Course Recommendation",
        "Dropout Prediction",
        "AI Chatbot",
        "Sentiment Analysis",
        "Enrollment Forecast"
    ]
)

# ---------------------------------------------------
# Course Recommendation UI
# ---------------------------------------------------

if menu == "Course Recommendation":

    st.header("Course Recommendation System")

    student_id = st.number_input("Enter Student ID",1)

    rec_data = pd.DataFrame({
        'student_id':[1,1,1,2,2,3,3,3],
        'course_id':[101,102,103,101,103,102,103,104],
        'rating':[4.5,3.0,5.0,4.0,2.5,3.5,4.0,5.0]
    })

    if st.button("Recommend Courses"):

        courses = recommend_courses(student_id, rec_data)

        st.success(f"Recommended Courses: {courses}")


# ---------------------------------------------------
# Dropout Prediction UI
# ---------------------------------------------------

elif menu == "Dropout Prediction":

    st.header("Student Dropout Prediction")

    attendance = st.slider("Attendance %",0,100,70)

    grades = st.slider("Grades",0,100,60)

    courses_completed = st.slider("Courses Completed",0,10,1)

    drop_data = pd.DataFrame({

        'attendance':[90,70,85,60,95],
        'grades':[85,65,75,50,90],
        'courses_completed':[3,1,2,0,4],
        'dropped_out':[0,1,0,1,0]

    })

    X = drop_data.drop('dropped_out',axis=1)

    y = drop_data['dropped_out']

    predictor = DropoutPredictor()

    predictor.train(X,y)

    if st.button("Predict Dropout"):

        new_student = pd.DataFrame({

            'attendance':[attendance],
            'grades':[grades],
            'courses_completed':[courses_completed]

        })

        prob,_ = predictor.predict(new_student)

        st.warning(f"Dropout Probability: {prob}")


# ---------------------------------------------------
# Chatbot UI
# ---------------------------------------------------

elif menu == "AI Chatbot":

    st.header("AI Student Support Chatbot")

    user_query = st.text_input("Ask a question")

    if st.button("Ask AI"):

        response = get_chatbot_response(user_query)

        st.write(response)


# ---------------------------------------------------
# Sentiment Analysis UI
# ---------------------------------------------------

elif menu == "Sentiment Analysis":

    st.header("Student Feedback Sentiment")

    feedback = st.text_area("Enter feedback")

    if st.button("Analyze"):

        score = analyze_sentiment(feedback)

        st.write("Sentiment Score:",score)


# ---------------------------------------------------
# Enrollment Forecast UI
# ---------------------------------------------------

elif menu == "Enrollment Forecast":

    st.header("Enrollment Forecast")

    ts_data = pd.Series(

        [100,120,110,130,140,150],

        index=pd.date_range('2025-01', periods=6, freq='M')

    )

    forecast = forecast_enrollments(ts_data)

    st.write("Next 3 Month Forecast")

    st.write(forecast)
