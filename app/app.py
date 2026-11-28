import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Predicting Student Dropout in Higher Education")

st.write(
    """
    This application uses machine learning to estimate dropout risk
    among higher education students.

    The predictions are intended to support early identification
    and student support. They should not be treated as certain outcomes.
    """
)


# --------------------------------------------------
# 2. LOAD THE SAVED MODELS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MAIN_MODEL_PATH = PROJECT_DIR / "models" / "student_dropout_model.pkl"
INDIVIDUAL_MODEL_PATH = PROJECT_DIR / "models" / "single_student_model.pkl"

try:
    main_model_data = joblib.load(MAIN_MODEL_PATH)
    individual_model_data = joblib.load(INDIVIDUAL_MODEL_PATH)

    main_model = main_model_data["model"]
    main_features = main_model_data["features"]
    main_threshold = main_model_data["threshold"]

    individual_model = individual_model_data["model"]
    individual_features = individual_model_data["features"]
    individual_threshold = individual_model_data["threshold"]

except FileNotFoundError as error:
    st.error(f"Could not find a model file: {error}")
    st.stop()

except KeyError as error:
    st.error(f"A required item is missing from a saved model file: {error}")
    st.stop()


# --------------------------------------------------
# 3. CREATE TWO TABS
# --------------------------------------------------

csv_tab, individual_tab = st.tabs(
    ["📂 CSV Prediction", "👤 Individual Prediction"]
)


# ==================================================
# TAB 1: CSV PREDICTION
# ==================================================

with csv_tab:

    st.header("Predict Dropout Risk from a CSV File")

    st.write(
        """
        Upload a CSV file containing student information.
        The application will predict dropout risk for students
        whose final outcome is either Dropout or Graduate.
        Students whose outcome is Enrolled are excluded.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload your student CSV file",
        type=["csv"],
        key="csv_upload"
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data")
            st.write("Original number of rows:", len(data))

            # Check that the Target column exists
            if "Target" not in data.columns:

                st.error(
                    "The uploaded CSV must contain a column named 'Target'."
                )

            else:

                # Keep only Dropout and Graduate students
                original_rows = len(data)

                data = data[
                    data["Target"].isin(["Dropout", "Graduate"])
                ].copy()

                excluded_rows = original_rows - len(data)

                # Create the first-semester missing-grade feature
                if "no_grade_1st" not in data.columns:

                    if "Curricular units 1st sem (grade)" in data.columns:

                        data["no_grade_1st"] = (
                            data["Curricular units 1st sem (grade)"] == 0
                        ).astype(int)

                # Check that all model features are present
                missing_features = [
                    feature
                    for feature in main_features
                    if feature not in data.columns
                ]

                if missing_features:

                    st.error(
                        "The uploaded CSV is missing these required columns: "
                        + ", ".join(missing_features)
                    )

                elif data.empty:

                    st.warning(
                        "No Dropout or Graduate students were found "
                        "in the uploaded CSV."
                    )

                else:

                    # Select the features required by the model
                    X = data[main_features].copy()

                    # Check that model inputs are numeric
                    non_numeric = X.select_dtypes(
                        exclude=["number", "bool"]
                    ).columns.tolist()

                    if non_numeric:

                        st.error(
                            "These columns must contain numeric values: "
                            + ", ".join(non_numeric)
                        )

                    else:

                        # Predict dropout probabilities
                        probabilities = main_model.predict_proba(X)[:, 1]

                        # Apply the selected threshold
                        predictions = (
                            probabilities >= main_threshold
                        ).astype(int)

                        # Create the results table
                        results = data.copy()

                        results["Dropout probability"] = probabilities

                        results["Prediction"] = [
                            "Dropout risk"
                            if prediction == 1
                            else "Not flagged as dropout risk"
                            for prediction in predictions
                        ]

                        # Show summary metrics
                        st.subheader("Prediction Summary")

                        col1, col2, col3, col4 = st.columns(4)

                        col1.metric(
                            "Original students",
                            original_rows
                        )

                        col2.metric(
                            "Excluded Enrolled",
                            excluded_rows
                        )

                        col3.metric(
                            "Students analysed",
                            len(data)
                        )

                        col4.metric(
                            "Flagged as dropout risk",
                            int(predictions.sum())
                        )

                        # Show results
                        st.subheader("Prediction Results")

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        # Download results
                        csv_output = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="Download prediction results",
                            data=csv_output,
                            file_name="student_dropout_predictions.csv",
                            mime="text/csv"
                        )

        except Exception as error:

            st.error(
                f"Something went wrong while processing the CSV file: {error}"
            )


# ==================================================
# TAB 2: INDIVIDUAL STUDENT PREDICTION
# ==================================================

with individual_tab:

    st.header("Individual Student Prediction")

    st.write(
        """
        Enter six first-semester student characteristics.

        This tab uses a separate six-feature Logistic Regression model
        to estimate the student's dropout probability.
        """
    )

    with st.form("individual_prediction_form"):

        age = st.number_input(
            "Age at enrollment",
            min_value=16,
            max_value=100,
            value=20,
            step=1
        )

        tuition = st.selectbox(
            "Tuition fees up to date?",
            options=[1, 0],
            format_func=lambda value: "Yes" if value == 1 else "No"
        )

        enrolled_units = st.number_input(
            "Curricular units 1st semester (enrolled)",
            min_value=0,
            max_value=30,
            value=6,
            step=1
        )

        approved_units = st.number_input(
            "Curricular units 1st semester (approved)",
            min_value=0,
            max_value=30,
            value=5,
            step=1
        )

        grade = st.number_input(
            "Curricular units 1st semester (grade)",
            min_value=0.0,
            max_value=20.0,
            value=12.0,
            step=0.5
        )

        debtor = st.selectbox(
            "Is the student a debtor?",
            options=[0, 1],
            format_func=lambda value: "No" if value == 0 else "Yes"
        )

        submitted = st.form_submit_button(
            "Predict dropout risk"
        )

    if submitted:

        # Prepare the student's information
        student_data = pd.DataFrame(
            [
                {
                    "Age at enrollment": age,
                    "Tuition fees up to date": tuition,
                    "Curricular units 1st sem (enrolled)": enrolled_units,
                    "Curricular units 1st sem (approved)": approved_units,
                    "Curricular units 1st sem (grade)": grade,
                    "Debtor": debtor
                }
            ]
        )

        # Make sure the columns are in the correct model order
        student_data = student_data[individual_features]

        # Predict probability
        probability = individual_model.predict_proba(
            student_data
        )[0, 1]

        # Apply the saved threshold
        prediction = probability >= individual_threshold

        # Display the result
        st.subheader("Prediction Result")

        st.metric(
            "Estimated dropout probability",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

        if prediction:

            st.warning(
                "The model flags this student as having elevated dropout risk."
            )

        else:

            st.success(
                "The model does not flag this student as having elevated dropout risk."
            )

        st.caption(
            """
            This is a model estimate based on six first-semester characteristics.
            It is not a guarantee of the student's future outcome.
            """
        )