"""Interactive student performance explorer."""
import joblib
import pandas as pd
import streamlit as st

from predictor.model import ARTIFACT, input_frame, train

st.set_page_config(page_title="Student Performance Lab", page_icon="📚", layout="wide")


@st.cache_resource
def get_bundle():
    # Only load the artifact produced locally by train.py.
    return joblib.load(ARTIFACT) if ARTIFACT.exists() else train()


st.title("Student Performance Lab")
st.caption("Explore study habits and estimate mathematics outcomes using the UCI Student Performance dataset.")

with st.spinner("Loading prediction models…"):
    bundle = get_bundle()
metrics = bundle["metrics"]
predict_tab, evaluate_tab, data_tab = st.tabs(["Prediction", "Model evaluation", "About the data"])

with predict_tab:
    st.subheader("Student profile")
    st.write("Adjust the inputs to explore the model's estimates.")
    left, right = st.columns(2)
    with left:
        study = st.selectbox(
            "Weekly study time", [1, 2, 3, 4], index=1,
            format_func=lambda x: {1: "Under 2 hours", 2: "2–5 hours", 3: "5–10 hours", 4: "Over 10 hours"}[x],
        )
        failures = st.slider("Past class failures", 0, 4, 0)
        absences = st.slider("Recorded school absences", 0, 93, 4)
    with right:
        activities = st.selectbox("Extracurricular activities", ["No", "Yes"])
        free = st.slider("Free time after school", 1, 5, 3, help="1 = very low, 5 = very high")
        social = st.slider("Going out with friends", 1, 5, 3, help="1 = very low, 5 = very high")
    frame = input_frame({
        "studytime": study, "failures": failures, "absences": absences,
        "activities": int(activities == "Yes"), "freetime": free, "goout": social,
    })
    grade = float(bundle["regressor"].predict(frame)[0])
    probability = float(bundle["classifier"].predict_proba(frame)[0, 1])
    st.divider()
    st.subheader("Estimated outcome")
    a, b = st.columns(2)
    a.metric("Predicted final grade", f"{grade:.1f} / 20")
    b.metric("Estimated pass probability", f"{probability:.0%}")
    st.progress(probability)
    st.caption("Pass means a final grade of at least 10/20. The two estimates come from separate models. Predictions are exploratory and can be wrong.")

with evaluate_tab:
    st.subheader("Held-out evaluation")
    st.write(f"{metrics['train_rows']} training records and {metrics['test_rows']} held-out records. Model selection uses five-fold cross-validation on the training split.")
    st.markdown("#### Grade prediction")
    reg = pd.DataFrame(metrics["regression"]).T
    st.dataframe(reg.rename(columns={"cv_mae": "CV MAE", "test_mae": "Test MAE", "test_rmse": "Test RMSE"}).round(3), width="stretch")
    st.caption(f"Selected by lowest cross-validation MAE · {metrics['selected_regressor']}")
    st.markdown("#### Pass classification")
    clf = pd.DataFrame(metrics["classification"]).T.drop(columns=["confusion_matrix"])
    st.dataframe(clf.rename(columns={
        "cv_balanced_accuracy": "CV balanced accuracy", "test_accuracy": "Test accuracy",
        "test_balanced_accuracy": "Test balanced accuracy", "test_roc_auc": "Test ROC AUC",
    }).round(3), width="stretch")
    st.caption(f"Selected by highest cross-validation balanced accuracy · {metrics['selected_classifier']}")
    matrix = metrics["classification"][metrics["selected_classifier"]]["confusion_matrix"]
    st.markdown("#### Selected classifier confusion matrix")
    st.dataframe(pd.DataFrame(matrix, index=["Actual fail", "Actual pass"], columns=["Predicted fail", "Predicted pass"]), width="stretch")
    st.markdown("#### Grade model feature importance")
    importance = pd.Series(metrics["permutation_mae_increase"], name="MAE increase").sort_values(ascending=False)
    st.bar_chart(importance)
    st.caption("Change in held-out MAE after shuffling each feature, averaged over 10 repeats. Small or negative values can occur. Importance does not imply causation.")

with data_tab:
    st.subheader("Dataset and limitations")
    st.write("The UCI Student Performance mathematics subset contains 395 records from two Portuguese secondary schools. The final grade ranges from 0 to 20.")
    st.markdown("""
    - Inputs cover study time, previous failures, absences, activities, free time and social outings.
    - First- and second-period grades are excluded from model inputs.
    - Absences must be known at prediction time. The dataset does not establish when each absence was recorded.
    - Results may not generalize to other schools or cohorts. Associations do not establish causation.
    - Avoid using this tool for admissions, grading or other high-stakes decisions.
    """)
    st.markdown("[UCI Student Performance dataset](https://doi.org/10.24432/C5TG7T) · CC BY 4.0")
