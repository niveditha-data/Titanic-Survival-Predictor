import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Predictor")
st.write("Explore whether a Titanic passenger might have survived.")

st.info("Enter passenger details below to generate a prediction.")

pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.radio("Sex", ["Female", "Male"], horizontal=True)

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Fare Paid", 0.0, 500.0, 30.0)

st.divider()

if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        passenger = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(passenger)[0][1]
        prediction = model.predict(passenger)[0]

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        if prediction == 1:
            st.success("The model predicts that the passenger may have survived.")
        else:
            st.error("The model predicts that the passenger may not have survived.")

    except FileNotFoundError:
        st.error("Model file not found. Please check model.joblib.")

    except Exception as e:
        st.error(f"Something went wrong: {e}")

st.caption(
    "Educational project using a Decision Tree trained on the Titanic dataset. "
    "Predictions are estimates, not historical certainty."
)