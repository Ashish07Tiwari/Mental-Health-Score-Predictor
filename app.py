
import streamlit as st
import pandas as pd
import numpy as np
import sys

from src.Pipelines.predict_pipeline import PredictPipeline


st.set_page_config(
    page_title="Mental Health Score Prediction",
    page_icon="🧠",
    layout="centered"
)


st.markdown(
    """
    <style>

    .main {
        padding-top: 20px;
    }

    .title {
        text-align: center;
        font-size: 40px;
        font-weight: bold;
        margin-bottom: 10px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .stButton > button {
        width: 100%;
        height: 50px;
        font-size: 18px;
        font-weight: bold;
    }

    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True
)


st.markdown(
    '<div class="title">Mental Health Score Prediction 🧠</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict mental health scores based on social media usage and lifestyle habits.</div>',
    unsafe_allow_html=True
)


with st.form("mental_health_form"):

    st.subheader("Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=100,
            value=21,
            step=1
        )

    with col2:
        gender = st.selectbox(
            "Gender",
            options=["Male", "Female"]
        )

    col3, col4 = st.columns(2)

    with col3:
        country = st.text_input(
            "Country",
            value="India"
        )

    with col4:
        academic_level = st.selectbox(
            "Academic Level",
            options=[
                "High School",
                "Undergraduate",
                "Graduate"
            ]
        )

    st.markdown("---")

    st.subheader("Social Media Usage")

    col5, col6 = st.columns(2)

    with col5:
        most_used_platform = st.selectbox(
            "Most Used Platform",
            options=[
                "Instagram",
                "Facebook",
                "TikTok",
                "Twitter",
                "YouTube",
                "LinkedIn",
                "Snapchat",
                "WhatsApp",
                "Other"
            ]
        )

    with col6:
        purpose_of_use = st.selectbox(
            "Purpose Of Use",
            options=[
                "Entertainment",
                "Education",
                "Social Interaction",
                "Information",
                "Other"
            ]
        )

    col7, col8 = st.columns(2)

    with col7:
        avg_daily_usage_hours = st.number_input(
            "Average Daily Usage Hours",
            min_value=0.0,
            max_value=24.0,
            value=4.0,
            step=0.5
        )

    with col8:
        daily_unlocks = st.number_input(
            "Daily Unlocks",
            min_value=0,
            max_value=1000,
            value=100,
            step=1
        )

    st.markdown("---")

    st.subheader("Lifestyle Information")

    col9, col10 = st.columns(2)

    with col9:
        study_hours = st.number_input(
            "Study Hours",
            min_value=0.0,
            max_value=24.0,
            value=5.0,
            step=0.5
        )

    with col10:
        physical_activity_hours = st.number_input(
            "Physical Activity Hours",
            min_value=0.0,
            max_value=24.0,
            value=2.0,
            step=0.5
        )

    col11, col12 = st.columns(2)

    with col11:
        sleep_hours = st.number_input(
            "Sleep Hours Per Night",
            min_value=0.0,
            max_value=24.0,
            value=7.0,
            step=0.5
        )

    with col12:
        stress_level = st.selectbox(
            "Stress Level",
            options=[
                "Low",
                "Medium",
                "High"
            ]
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "Predict Mental Health Score"
    )


if submitted:

    try:

        # -------------------------------------------------
        # Create Input DataFrame
        # -------------------------------------------------

        custom_data = pd.DataFrame(
            {
                "Age": [age],
                "Gender": [gender],
                "Country": [country],
                "Academic_Level": [academic_level],
                "Most_Used_Platform": [most_used_platform],
                "Purpose_Of_Use": [purpose_of_use],
                "Avg_Daily_Usage_Hours": [avg_daily_usage_hours],
                "Daily_Unlocks": [daily_unlocks],
                "Study_Hours": [study_hours],
                "Physical_Activity_Hours": [physical_activity_hours],
                "Sleep_Hours_Per_Night": [sleep_hours],
                "Stress_Level": [stress_level]
            }
        )

        st.markdown("---")

        st.subheader("User Information")

        st.dataframe(
            custom_data,
            use_container_width=True
        )
        custom_data.rename(
            columns={
                "Country": "Grouped_Countries",
                "Most_Used_Platform": "Grouped_Platforms"
            },
            inplace=True
        )
        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------

        predict_pipeline = PredictPipeline()

        prediction = predict_pipeline.predict(custom_data)

        prediction_value = float(prediction[0])

        # -------------------------------------------------
        # Prediction Result
        # -------------------------------------------------

        st.markdown("---")

        st.subheader("Prediction Result")

        st.metric(
            label="Predicted Mental Health Score",
            value=f"{prediction_value:.2f}"
        )

        st.success(
            "Mental Health Score Prediction Generated Successfully!"
        )

    except Exception as e:

        st.error(
            "An error occurred while making the prediction."
        )

        st.exception(e)
