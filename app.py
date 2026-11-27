
import tempfile
from pathlib import Path

import librosa
import pandas as pd
import streamlit as st

from predict_audio import predict_rumble


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Elephant Behaviour Analysis",
    page_icon="🐘",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
RESULTS_DIR = OUTPUT_DIR / "behaviour_classification"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data
def load_cv_results():
    path = RESULTS_DIR / "cv_results.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_prediction_table():
    path = RESULTS_DIR / "prediction_table.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def show_confusion_matrix(task):
    path = RESULTS_DIR / f"confusion_{task.lower()}.png"

    if path.exists():
        st.image(
            str(path),
            caption=f"{task} - Best Model Confusion Matrix",
            use_container_width=True
        )
    else:
        st.warning(f"Confusion matrix not found: {path.name}")


def show_metric(value, label):
    st.metric(label=label, value=value)


# ============================================================
# HEADER
# ============================================================

st.title("🐘 Elephant Behaviour & Demography Analysis")

st.markdown(
    """
    An acoustic machine-learning system for analysing elephant rumble
    recordings and predicting behavioural and demographic characteristics.
    """
)

st.divider()


# ============================================================
# NAVIGATION
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Project Overview",
    "📊 Model Evaluation",
    "⚖️ Model Comparisons",
    "📈 Visualizations",
    "🎧 Audio Prediction"
])


# ============================================================
# TAB 1: PROJECT OVERVIEW
# ============================================================

with tab1:

    st.header("Project Overview")

    st.markdown(
        """
        ### Design and Development of an Acoustic Sensor-Based Smart
        System for Early Detection of Wild Elephants and Mitigation
        of Human–Elephant Conflict

        This project explores acoustic machine learning for analysing
        elephant vocalisations. The current classification pipeline
        focuses on rumble recordings from the Dzanga-Bai dataset.
        """
    )

    st.subheader("Project Objectives")

    st.markdown(
        """
        - Analyse acoustic features extracted from elephant rumble recordings.
        - Compare different pretrained audio feature extractors.
        - Evaluate machine-learning classifiers for multiple prediction tasks.
        - Identify the best feature extractor and classifier combination
          for each task.
        - Use the saved models to predict characteristics of new rumble audio.
        """
    )

    st.subheader("System Workflow")

    st.code(
        """
        Elephant Rumble Audio
                 |
                 v
        Audio Preprocessing
        (Mono, 4 kHz, Filtering, Normalisation)
                 |
                 v
        Pretrained Feature Extractors
          |       |       |       |
        VGGish  YAMNet  BirdNET  Perch
          |       |       |       |
          v       v       v       v
             Acoustic Embeddings
                     |
                     v
          Feature Set Construction
          (Individual / Concatenated)
                     |
                     v
              ML Classifiers
             /      |       \\
            LR     SVM      RF
                     |
                     v
             Model Evaluation
                     |
                     v
        Behaviour / Distress / Age / Sex
        """,
        language="text"
    )

    st.subheader("Audio Feature Extractors")

    extractor_data = {
        "Feature Extractor": ["VGGish", "YAMNet", "BirdNET", "Perch"],
        "Purpose": [
            "Pretrained audio representation learning",
            "General audio event representations",
            "Bird and bioacoustic sound representations",
            "Pretrained animal sound representations"
        ]
    }

    st.dataframe(
        pd.DataFrame(extractor_data),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Prediction Tasks")

    c1, c2, c3, c4 = st.columns(4)

    c1.info("**Behaviour**\n\nPredicts the behavioural category.")
    c2.info("**Distress**\n\nPredicts the distress category.")
    c3.info("**Age**\n\nPredicts the age category.")
    c4.info("**Sex**\n\nPredicts the sex category.")

    st.subheader("Machine Learning Classifiers")

    st.markdown(
        """
        - **Logistic Regression:** Linear classification model.
        - **RBF SVM:** Support Vector Machine with a radial basis function kernel.
        - **Random Forest:** Ensemble of decision trees.
        - **Chance Baseline:** Stratified dummy classifier used for comparison.
        """
    )

    st.info(
        "The current application predicts from rumble recordings only. "
        "Automatic detection of elephant call types is not implemented."
    )


# ============================================================
# TAB 2: MODEL EVALUATION
# ============================================================

with tab2:

    st.header("Model Evaluation")

    st.markdown(
        """
        The models were evaluated using **Stratified Group 5-Fold
        Cross-Validation**, repeated with three random seeds.

        Recordings from the same recording session were kept together
        in each fold to reduce the risk of related recordings appearing
        in both training and testing folds.
        """
    )

    st.subheader("Evaluation Method")

    st.markdown(
        """
        **Cross-validation configuration**

        - Number of folds: 5
        - Random seeds: 0, 1, 2
        - Grouping: Recording session (`opp_###`)
        - Primary metric: Macro-F1
        - Secondary metric: Balanced Accuracy

        Each fold trains on the training sessions and generates
        predictions for its held-out sessions.
        """
    )

    st.subheader("Evaluation Metrics")

    m1, m2 = st.columns(2)

    with m1:
        st.markdown("**Macro-F1 Score**")
        st.write(
            "Calculates the F1 score for each class and takes their "
            "unweighted average. It gives equal importance to every class."
        )

    with m2:
        st.markdown("**Balanced Accuracy**")
        st.write(
            "Calculates the average recall across classes, helping "
            "evaluate performance when class distributions are unequal."
        )

    cv_results = load_cv_results()

    if cv_results is not None:

        st.success("Cross-validation results loaded successfully.")

        st.subheader("Overall Evaluation Results")

        selected_task = st.selectbox(
            "Select prediction task",
            ["Behaviour", "Distress", "Age", "Sex"],
            key="evaluation_task"
        )

        task_results = cv_results[
            cv_results["task"] == selected_task
        ].sort_values("macro_f1", ascending=False)

        st.dataframe(
            task_results,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Best Model Performance")

        actual_models = task_results[
            ~task_results["classifier"].str.startswith("Chance")
        ]

        if not actual_models.empty:

            best_row = actual_models.iloc[0]

            a, b, c = st.columns(3)

            a.metric(
                "Best Macro-F1",
                f"{best_row['macro_f1']:.3f}"
            )

            b.metric(
                "Balanced Accuracy",
                f"{best_row['balanced_acc']:.3f}"
            )

            c.metric(
                "Best Classifier",
                best_row["classifier"]
            )

            st.write(
                f"**Feature set:** {best_row['features']}"
            )

    else:
        st.warning(
            "cv_results.csv was not found. Run "
            "4_behaviour_classification.py first."
        )

    prediction_table = load_prediction_table()

    if prediction_table is not None:

        st.subheader("Out-of-Fold Prediction Results")

        st.write(
            "These are the saved predictions from the cross-validation "
            "evaluation, alongside their actual labels."
        )

        st.dataframe(
            prediction_table,
            use_container_width=True,
            hide_index=True
        )

        csv_data = prediction_table.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction Table",
            data=csv_data,
            file_name="prediction_table.csv",
            mime="text/csv"
        )

    else:
        st.warning("prediction_table.csv was not found.")


# ============================================================
# TAB 3: MODEL COMPARISONS
# ============================================================

with tab3:

    st.header("Model Comparisons")

    st.markdown(
        """
        The classification script compares four individual feature
        extractors and one concatenated feature set.

        Each feature set is evaluated using Logistic Regression,
        RBF SVM and Random Forest. A stratified chance baseline
        is also evaluated separately.
        """
    )

    cv_results = load_cv_results()

    if cv_results is not None:

        task_choice = st.selectbox(
            "Choose prediction task",
            ["Behaviour", "Distress", "Age", "Sex"],
            key="comparison_task"
        )

        comparison = cv_results[
            cv_results["task"] == task_choice
        ].copy()

        comparison = comparison.sort_values(
            "macro_f1",
            ascending=False
        )

        st.subheader(f"{task_choice} - Performance Comparison")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Macro-F1 Comparison")

        chart_data = comparison[
            comparison["classifier"].str.startswith("Chance") == False
        ].copy()

        chart_data["Combination"] = (
            chart_data["features"] + " + " + chart_data["classifier"]
        )

        chart_data = chart_data.set_index("Combination")

        st.bar_chart(
            chart_data["macro_f1"],
            y_label="Macro-F1 Score"
        )

        st.subheader("Best Combination")

        if not chart_data.empty:

            best_combination = chart_data["macro_f1"].idxmax()

            st.success(f"Best combination: {best_combination}")

            best_score = chart_data.loc[
                best_combination, "macro_f1"
            ]

            st.metric("Best Macro-F1 Score", f"{best_score:.3f}")

        st.subheader("Compare All Four Tasks")

        summary_rows = []

        for task in ["Behaviour", "Distress", "Age", "Sex"]:

            task_data = cv_results[
                (cv_results["task"] == task)
                & (~cv_results["classifier"].str.startswith("Chance"))
            ]

            if not task_data.empty:

                best = task_data.loc[
                    task_data["macro_f1"].idxmax()
                ]

                summary_rows.append({
                    "Task": task,
                    "Best Feature Set": best["features"],
                    "Best Classifier": best["classifier"],
                    "Macro-F1": best["macro_f1"],
                    "Balanced Accuracy": best["balanced_acc"]
                })

        if summary_rows:

            st.dataframe(
                pd.DataFrame(summary_rows),
                use_container_width=True,
                hide_index=True
            )

    else:
        st.warning(
            "Comparison data unavailable. "
            "Please generate cv_results.csv first."
        )


# ============================================================
# TAB 4: VISUALIZATIONS
# ============================================================

with tab4:

    st.header("Confusion Matrices")

    st.markdown(
        """
        These confusion matrices show the normalised classification
        results of the selected best model for each prediction task.

        - Rows represent actual classes.
        - Columns represent predicted classes.
        - Values represent the proportion of each actual class
          assigned to each predicted class.
        """
    )

    task_choice = st.selectbox(
        "Select a task",
        ["Behaviour", "Distress", "Age", "Sex"],
        key="matrix_task"
    )

    show_confusion_matrix(task_choice)

    st.divider()

    st.subheader("All Confusion Matrices")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Behaviour**")
        show_confusion_matrix("Behaviour")

        st.markdown("**Age**")
        show_confusion_matrix("Age")

    with col2:
        st.markdown("**Distress**")
        show_confusion_matrix("Distress")

        st.markdown("**Sex**")
        show_confusion_matrix("Sex")


# ============================================================
# TAB 5: AUDIO PREDICTION
# ============================================================

with tab5:

    st.header("New Audio Prediction")

    st.write(
        "Upload a new, isolated elephant recording to predict "
        "behaviour, distress, age and sex using your saved models."
    )

    st.info(
        "These four models were trained on recordings only. "
        "Upload a rumble, roar or trumpet. "
        "This app  automatically identify call type."
    )

    st.subheader("1. Upload a Rumble Recording")

    uploaded = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "flac", "ogg"]
    )

    if uploaded is not None:

        suffix = Path(uploaded.name).suffix or ".wav"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as tmp:
            tmp.write(uploaded.getbuffer())
            audio_path = tmp.name

        st.audio(uploaded)

        try:
            audio_duration = float(
                librosa.get_duration(path=audio_path)
            )

            st.caption(
                f"Audio duration: {audio_duration:.2f} seconds"
            )

        except Exception as exc:

            audio_duration = 0.0
            st.error(f"Could not read this audio file: {exc}")

        st.subheader("2. Set Rumble Segment and Frequency Range")

        st.caption(
            "For a file containing one rumble, use the full clip. "
            "If the file contains silence or other sounds, select "
            "the rumble's start and end times."
        )

        c1, c2 = st.columns(2)

        with c1:
            start_time = st.number_input(
                "Rumble start time (seconds)",
                min_value=0.0,
                max_value=max(audio_duration, 0.0),
                value=0.0,
                step=0.1
            )

        with c2:
            end_time = st.number_input(
                "Rumble end time (seconds)",
                min_value=0.1,
                max_value=max(audio_duration, 0.1),
                value=max(audio_duration, 0.1),
                step=0.1
            )

        c3, c4 = st.columns(2)

        with c3:
            low_hz = st.number_input(
                "Low frequency limit (Hz)",
                min_value=1.0,
                max_value=1999.0,
                value=20.0,
                step=10.0
            )

        with c4:
            high_hz = st.number_input(
                "High frequency limit (Hz)",
                min_value=2.0,
                max_value=2000.0,
                value=1000.0,
                step=10.0
            )

        st.caption(
            "The original training data used expert-annotated "
            "frequency limits. The defaults (20–1000 Hz) are "
            "starting values, not automatically detected limits."
        )

        if st.button(
            "Generate Predictions",
            type="primary",
            disabled=(audio_duration <= 0)
        ):

            if end_time <= start_time:
                st.error("End time must be greater than start time.")

            elif high_hz <= low_hz:
                st.error(
                    "High frequency must be greater than low frequency."
                )

            elif end_time > audio_duration + 0.01:
                st.error(
                    "End time cannot exceed the audio duration."
                )

            else:

                try:

                    with st.spinner(
                        "Extracting audio embeddings and running saved models. "
                        "The first run may take longer."
                    ):

                        predictions, details = predict_rumble(
                            audio_path=audio_path,
                            results_dir=str(RESULTS_DIR),
                            start_time=float(start_time),
                            end_time=float(end_time),
                            low_hz=float(low_hz),
                            high_hz=float(high_hz)
                        )

                    st.success("Predictions generated successfully!")

                    st.subheader("3. Prediction Results")

                    labels = list(predictions.keys())

                    cols = st.columns(len(labels))

                    for col, label in zip(cols, labels):

                        with col:
                            st.metric(
                                label=label,
                                value=predictions[label]
                            )

                    with st.expander("View Model Details"):

                        st.write(
                            "Analysed rumble duration: "
                            f"{details['duration_seconds']:.2f} seconds"
                        )

                        for task, info in details["tasks"].items():

                            st.write(
                                f"**{task}:** "
                                f"Feature set = {info['feature_set']} | "
                                f"Classifier = {info['classifier']}"
                            )

                    st.warning(
                        "These are model predictions, not verified "
                        "ground-truth labels. Their reliability depends "
                        "on the new recording being comparable to the "
                        "training recordings and on the selected "
                        "frequency range."
                    )

                except Exception as exc:

                    st.error("Prediction could not be completed.")
                    st.exception(exc)

    else:

        st.markdown(
            """
            **What happens after upload?**

            1. Audio is converted to mono at 4 kHz.
            2. The selected segment is filtered and normalised.
            3. VGGish, YAMNet, BirdNET and Perch generate embeddings.
            4. Each saved task model uses its selected feature set.
            5. Predictions for Behaviour, Distress, Age and Sex are displayed.
            """
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Elephant Acoustic Behaviour Classification Project | "
    "Evaluation results and saved models are loaded from "
    "outputs/behaviour_classification/"
)
