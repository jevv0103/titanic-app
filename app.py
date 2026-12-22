from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

HERE = Path(__file__).parent
PORTS = {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}

st.set_page_config(page_title="Titanic Survival", page_icon="🚢", layout="wide")
st.title("Titanic Survival 🚢")


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data" / "train.csv")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "models" / "titanic.joblib")


def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n"
            f"**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


# ---------- 1. data and EDA ----------
df = load_data()
st.dataframe(df, hide_index=True, height=250)

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(df))
col2.metric("Survival rate", f"{df['Survived'].mean():.0%}")
col3.metric("Missing values", int(df.isna().sum().sum()))

tab_sex, tab_age, tab_predict = st.tabs(
    ["Survival by sex", "Age", "Predict survival"])

with tab_sex:
    rate = df.groupby("Sex")["Survived"].mean().reset_index()
    st.plotly_chart(px.bar(rate, x="Sex", y="Survived", color="Sex",
                           text_auto=".0%"))
    r = rate.set_index("Sex")["Survived"]
    explain("It compares the survival rate of two groups.",
            f"Women: {r['female']:.0%} survived. Men: {r['male']:.0%}.",
            "Sex is likely a strong feature for the model.")

with tab_age:
    st.plotly_chart(px.histogram(df, x="Age", color="Survived", nbins=30))
    explain("A histogram shows how ages are spread.",
            f"Median age is {df['Age'].median():.0f}; "
            f"{df['Age'].isna().sum()} ages are missing.",
            "Missing ages must be filled before training.")

# ---------- 3. prediction ----------
with tab_predict:
    if not (HERE / "models" / "titanic.joblib").exists():
        st.error("No model found. Run train_model.py first.")
        st.stop()
    model = load_model()

    with st.form("predict_form"):
        left, right = st.columns(2)
        pclass = left.selectbox("Ticket class (1 = first)", [1, 2, 3], index=None)
        sex = right.selectbox("Sex", ["female", "male"], index=None)
        age = left.number_input("Age (years)", min_value=0.0, max_value=100.0,
                                value=None)
        fare = right.number_input("Fare (British pounds)", min_value=0.0,
                                  value=None)
        sibsp = left.number_input("Siblings / spouses aboard", min_value=0,
                                  step=1, value=None)
        parch = right.number_input("Parents / children aboard", min_value=0,
                                   step=1, value=None)
        embarked = left.selectbox("Port of boarding", list(PORTS), index=None,
                                  format_func=PORTS.get)
        submitted = st.form_submit_button("Predict")

    if submitted:
        values = {"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
                  "Parch": parch, "Fare": fare, "Embarked": embarked}
        if None in values.values():
            st.error("Please fill in every field.")
        else:
            # same steps as training: get_dummies, then same columns
            X_new = pd.get_dummies(pd.DataFrame([values]), dtype=int)
            X_new = X_new.reindex(columns=model.feature_names_in_, fill_value=0)
            survived = model.predict(X_new)[0]
            chance = model.predict_proba(X_new)[0][1]  # bonus
            st.success("Survived" if survived == 1 else "Did not survive")
            st.write(f"The model's estimated chance of survival is **{chance:.0%}**.")
