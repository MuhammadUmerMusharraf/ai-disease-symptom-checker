import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="AI Disease Symptom Checker",
    page_icon="🩺",
    layout="centered"
)

data = {
    "fever":        [1,1,1,0,0,0,0,1,0,0,1,0],
    "cough":        [1,1,0,0,0,0,0,1,0,0,1,0],
    "sore_throat":  [1,1,0,0,0,0,0,1,0,0,1,0],
    "headache":     [1,0,1,1,1,0,0,0,1,0,0,1],
    "runny_nose":   [1,1,0,0,0,1,1,1,0,0,0,0],
    "sneezing":     [0,1,0,0,0,1,1,0,0,0,0,0],
    "body_pain":    [1,1,1,0,0,0,0,1,0,0,1,0],
    "nausea":       [0,0,1,1,1,0,0,0,1,1,0,1],
    "vomiting":     [0,0,0,0,1,0,0,0,1,1,0,0],
    "stomach_pain": [0,0,0,0,1,0,0,0,1,1,0,0],
    "itchy_eyes":   [0,0,0,0,0,1,1,0,0,0,0,0],
    "fatigue":      [1,1,1,0,1,0,0,1,0,0,1,1],
    "disease": [
        "Flu",
        "Common Cold",
        "Dengue-like Fever",
        "Migraine",
        "Food Poisoning",
        "Allergy",
        "Seasonal Allergy",
        "Flu",
        "Gastric Infection",
        "Food Poisoning",
        "Viral Fever",
        "Migraine"
    ]
}

df = pd.DataFrame(data)

X = df.drop("disease", axis=1)
y = df["disease"]

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

st.title("🩺 AI Disease Symptom Checker")
st.write("Select your symptoms and the AI will predict a possible condition.")

st.warning("This is an educational AI project only. It is not a real medical diagnosis system.")

st.subheader("Select Symptoms:")

fever = st.checkbox("Fever")
cough = st.checkbox("Cough")
sore_throat = st.checkbox("Sore Throat")
headache = st.checkbox("Headache")
runny_nose = st.checkbox("Runny Nose")
sneezing = st.checkbox("Sneezing")
body_pain = st.checkbox("Body Pain")
nausea = st.checkbox("Nausea")
vomiting = st.checkbox("Vomiting")
stomach_pain = st.checkbox("Stomach Pain")
itchy_eyes = st.checkbox("Itchy Eyes")
fatigue = st.checkbox("Fatigue")

symptoms = [[
    int(fever),
    int(cough),
    int(sore_throat),
    int(headache),
    int(runny_nose),
    int(sneezing),
    int(body_pain),
    int(nausea),
    int(vomiting),
    int(stomach_pain),
    int(itchy_eyes),
    int(fatigue)
]]

if st.button("Predict Disease"):
    if sum(symptoms[0]) == 0:
        st.error("Please select at least one symptom.")
    else:
        prediction = model.predict(symptoms)[0]
        st.success(f"Possible Condition: {prediction}")

        st.info(
            "Please consult a doctor for proper medical advice. "
            "This app is only for learning and demonstration."
        )

st.subheader("About This Project")
st.write("""
This AI project uses a Machine Learning classification model.
The user selects symptoms, then the model predicts a possible disease or condition.
The model is trained using a small educational dataset.
""")