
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
    # PROJECT SUMMARY & DETAILED EXPLANATIONS
    # ============================================================

    st.divider()
    st.header("Project Summary & Detailed Explanations")

    st.markdown("""
    This project investigates the use of machine learning and pretrained
    audio representations to analyse elephant rumble vocalisations and
    predict behavioural and demographic labels from acoustic data.

    The system compares multiple audio feature extraction models and
    machine learning classifiers to identify combinations that perform
    best on the labelled dataset.
    """)

    # ------------------------------------------------------------
    # SCIENTIFIC BASIS
    # ------------------------------------------------------------

    st.subheader("1. Scientific Basis of Elephant Vocal Communication")

    st.markdown("""
    Elephants are highly social animals that use vocal communication
    to maintain social relationships, coordinate group activities,
    respond to environmental conditions and communicate over distances.

    Rumbles are among the most common elephant vocalisations. Their
    acoustic properties, including spectral characteristics, temporal
    structure and frequency variation, can carry information related
    to social context, individual identity and emotional state.

    Research has documented associations between elephant vocalisations
    and behavioural contexts such as contact, social interactions,
    group coordination, disturbance, distress and other activities.

    These findings provide the scientific motivation for analysing
    elephant audio using machine learning. However, a vocalisation
    should not be interpreted as having one universal behavioural
    meaning. The association between sound and behaviour can depend
    on social context, caller characteristics, environment and
    recording conditions.

    In this project, the machine learning system learns patterns
    associated with the labels present in the annotated dataset.
    It does not independently establish the biological meaning
    of a sound.
    """)

    st.markdown("### Scientific References")

    st.markdown("""
    **1. Soltis, J. (2010). Vocal communication in African Elephants
    (Loxodonta africana). Zoo Biology, 29(2), 192–209.**

    A review of elephant vocal communication, vocal repertoires,
    rumble characteristics and their role in communication.

    [Read the paper](https://doi.org/10.1002/zoo.20251)

    **2. Soltis et al. (2005). African elephant vocal communication II:
    rumble variation reflects the individual identity and emotional
    state of callers. Animal Behaviour, 70, 589–599.**

    Examines variation in rumble acoustic structure and its relationship
    to caller identity and emotional arousal.

    [Read the paper](https://doi.org/10.1016/j.anbehav.2004.11.016)

    **3. Stoeger et al. (2008). Rumble vocalizations mediate
    interpartner distance in African elephants, Loxodonta africana.
    Animal Behaviour, 76, 1601–1608.**

    Investigates the relationship between rumble vocalisations,
    social partners and their movements.

    [Read the paper](https://doi.org/10.1016/j.anbehav.2008.06.022)

    **4. Does Social Complexity Drive Vocal Complexity?
    Insights from the Two African Elephant Species (2021).**

    Examines vocal repertoire and behavioural context across
    African elephant species, providing contextual observations
    relevant to elephant vocal communication.

    [Read the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8614502/)

    **5. Vocalizations of wild Asian elephants: Structural
    classification and social context (2009).**

    Examines acoustic structure and social context in wild Asian
    elephant vocalisations, including rumbles, trumpets, roars
    and chirps.

    [Read the paper](https://doi.org/10.1121/1.3224717)

    **6. Classification of African Elephant Loxodonta africana
    Rumbles Using Acoustic Parameters and Cluster Analysis (2005).**

    Investigates acoustic differences in rumble vocalisations
    and their association with observed group behaviours.

    [Read the paper](https://doi.org/10.1080/09524622.2005.9753544)
    """)

    # ------------------------------------------------------------
    # FEATURE EXTRACTION
    # ------------------------------------------------------------

    st.subheader("2. Why Feature Extraction Is Required")

    st.markdown("""
    Audio recordings are represented as digital waveforms consisting
    of thousands or millions of amplitude samples.

    Directly using raw waveforms for traditional machine learning
    classification would require dealing with large amounts of
    high-dimensional data.

    Feature extraction converts audio signals into compact numerical
    representations called embeddings. These representations are
    generated by pretrained neural networks that have learned
    patterns from large audio datasets.

    These learned representations can encode information about
    frequency patterns, acoustic structures, temporal characteristics
    and other sound-related patterns.

    In this project, the pretrained networks are used as feature
    extractors. Their extracted embeddings are subsequently used
    by traditional machine learning classifiers.

    Feature extraction therefore acts as the bridge between the
    audio signal and the machine learning classification stage.
    """)

    st.code("""
    Raw Elephant Audio
           |
           v
    Audio Preprocessing
           |
           v
    Pretrained Neural Networks
           |
           v
    Numerical Acoustic Embeddings
           |
           v
    Machine Learning Classifiers
           |
           v
    Predicted Labels
    """, language="text")

    st.subheader("Audio Feature Extraction: Detailed Explanation")

    st.markdown("""
    ### What is feature extraction?

    Raw audio is a waveform containing thousands of amplitude
    measurements over time. Machine-learning classifiers cannot
    directly use the raw recording in the same way that they use
    a structured numerical feature matrix.

    We therefore use four pretrained convolutional neural networks
    (CNNs) to transform the audio into numerical embeddings.

    These embeddings represent learned acoustic patterns in the
    recording. They are used as input features for the downstream
    machine-learning classifiers.
    """)

    st.markdown("### Four pretrained feature extractors")

    extractor_details = {
        "VGGish": (
            "Extracts learned sound representations using a "
            "pretrained audio neural network."
        ),
        "YAMNet": (
            "Extracts general audio-event representations using "
            "a pretrained sound classification network."
        ),
        "BirdNET": (
            "Extracts learned bioacoustic representations using "
            "a pretrained bird and animal sound model."
        ),
        "Perch": (
            "Extracts learned animal-vocalisation representations "
            "using Google's pretrained Perch model."
        )
    }

    for name, description in extractor_details.items():
        st.markdown(f"**{name}**")
        st.write(description)

    st.markdown("### How many numerical features are extracted?")

    st.write(
        "Each extractor produces an embedding vector. The number "
        "of dimensions depends on the output architecture of that "
        "pretrained model. The following table reads the actual "
        "feature columns from the generated Parquet files."
    )

    feature_files = {
        "VGGish": OUTPUT_DIR / "vggish_vocalisation_features.parquet",
        "YAMNet": OUTPUT_DIR / "yamnet_vocalisation_features.parquet",
        "BirdNET": OUTPUT_DIR / "birdnet_vocalisation_features.parquet",
        "Perch": OUTPUT_DIR / "perch_vocalisation_features.parquet"
    }

    dimension_rows = []
    feature_counts = {}

    for extractor, feature_path in feature_files.items():
        if feature_path.exists():
            try:
                feature_df = pd.read_parquet(feature_path)
                feature_columns = [
                    col for col in feature_df.columns
                    if col.startswith("feature_")
                ]

                count = len(feature_columns)
                feature_counts[extractor] = count

                dimension_rows.append({
                    "Feature Extractor": extractor,
                    "Embedding Dimensions": count,
                    "Available": "Yes"
                })

            except Exception as exc:
                dimension_rows.append({
                    "Feature Extractor": extractor,
                    "Embedding Dimensions": "Unavailable",
                    "Available": str(exc)
                })
        else:
            dimension_rows.append({
                "Feature Extractor": extractor,
                "Embedding Dimensions": "Not found",
                "Available": "Parquet file missing"
            })

    st.dataframe(
        pd.DataFrame(dimension_rows),
        use_container_width=True,
        hide_index=True
    )

    if len(feature_counts) == 4:
        total_dimensions = sum(feature_counts.values())

        st.metric(
            "Total dimensions in concatenated feature set",
            f"{total_dimensions:,}"
        )

        st.caption(
            "This is the sum of the four individual embedding "
            "dimensions before concatenation."
        )

    st.info(
        "The columns feature_0, feature_1, feature_2, etc. are "
        "learned embedding coordinates. They are not individually "
        "labelled physical measurements such as pitch, loudness "
        "or frequency."
    )

    st.markdown("### What happens to the extracted features?")

    st.markdown("""
    **Step 1 – Embedding extraction**

    Each preprocessed audio segment is passed through a pretrained
    CNN. The network generates a matrix of numerical embeddings
    for its audio windows.

    **Step 2 – Mean pooling**

    The embeddings across the audio windows are averaged to create
    one fixed-length vector per vocalisation.

    **Step 3 – Recording-level aggregation**

    In the classification script, the embeddings belonging to
    multiple rumble vocalisations in the same recording file are
    averaged again. This produces one feature vector per recording.

    **Step 4 – Feature-set construction**

    Five feature-set options are compared:

    - VGGish: only VGGish embeddings.
    - YAMNet: only YAMNet embeddings.
    - BirdNET: only BirdNET embeddings.
    - Perch: only Perch embeddings.
    - All (concat): embeddings from all four models joined into
      one longer numerical vector.

    **Important:** The classification script selects only columns
    beginning with `feature_`. Although the original feature
    extraction notebook also stores vocalisation duration, duration
    is excluded from the classifier input.
    """)

    st.markdown("### How machine-learning classifiers use these features")

    st.markdown("""
    The feature vectors are arranged into a numerical matrix:

    - Each row represents one recording file.
    - Each column represents one embedding dimension.
    - The target labels provide the known Behaviour, Distress,
      Age or Sex category for that recording.

    The classifiers learn relationships between these numerical
    representations and the annotated target labels.
    """)

    with st.expander("Logistic Regression – How it learns"):
        st.markdown("""
        - StandardScaler standardises the input dimensions.
        - Logistic Regression learns weights for the dimensions.
        - It calculates class scores and predicts the most likely
          class.
        - The project uses C=0.05 and balanced class weights.
        """)

    with st.expander("RBF Support Vector Machine – How it learns"):
        st.markdown("""
        - StandardScaler standardises the input.
        - PCA retains 95% of the input variance.
        - The RBF kernel learns nonlinear decision boundaries.
        - The project uses C=3 and balanced class weights.
        """)

    with st.expander("Random Forest – How it learns"):
        st.markdown("""
        - Builds an ensemble of 400 decision trees.
        - Trees learn decision rules from different feature
          dimensions and combinations.
        - Their predictions are combined to produce the final class.
        - The project uses balanced_subsample class weights and
          min_samples_leaf=2.
        """)

    st.markdown("### How is the best feature set selected?")

    st.markdown("""
    Five feature sets are compared with three actual classifiers:

    | Feature set | Classifiers |
    |---|---|
    | VGGish | LR, SVM, RF |
    | YAMNet | LR, SVM, RF |
    | BirdNET | LR, SVM, RF |
    | Perch | LR, SVM, RF |
    | All (concat) | LR, SVM, RF |

    This gives 15 feature-set and classifier combinations per
    prediction task. A stratified chance baseline is also evaluated
    separately for comparison.

    The combinations are evaluated using stratified, session-grouped
    5-fold cross-validation, repeated with three random seeds.
    Macro-F1 is used to select the best-performing combination.

    The selected feature set and classifier are saved separately
    for Behaviour, Distress, Age and Sex.
    """)

    st.warning(
        "The embeddings are learned numerical representations, "
        "not direct proof that a particular acoustic feature causes "
        "a specific elephant behaviour. Predictions reflect patterns "
        "learned from the labelled training recordings."
    )

    # ------------------------------------------------------------
    # FOUR FEATURE EXTRACTORS
    # ------------------------------------------------------------

    st.subheader("3. Why Four Feature Extractors Are Used")

    st.markdown("""
    This project compares four pretrained audio representation
    models: VGGish, YAMNet, BirdNET and Perch.

    The purpose of using four models is not that four extractors
    are scientifically mandatory. Instead, they provide different
    learned representations of audio.

    Each model was pretrained using different data, architectures
    or learning objectives. Consequently, their embeddings may
    represent acoustic patterns differently.

    By evaluating these representations on the same labelled
    elephant dataset, the project investigates which representation
    is most useful for the selected classification tasks.
    """)

    st.markdown("#### VGGish")

    st.markdown("""
    VGGish is a pretrained audio representation model designed
    to extract learned features from audio.

    It transforms sound into numerical embeddings that can be
    used for downstream classification tasks.

    In this project, VGGish embeddings are evaluated as one
    representation of elephant rumble recordings.
    """)

    st.markdown("#### YAMNet")

    st.markdown("""
    YAMNet is a pretrained general audio-event model developed
    using AudioSet.

    Although its original purpose is general audio-event
    recognition, its intermediate embeddings can be used as
    representations for other audio classification tasks.

    Here, the embeddings are evaluated on elephant rumble
    classification tasks rather than directly using its
    original audio-event predictions.
    """)

    st.markdown("#### BirdNET")

    st.markdown("""
    BirdNET is a pretrained bioacoustic model.

    In this project, BirdNET is used as an acoustic feature
    extractor. Its embeddings are repurposed for elephant
    vocalisation analysis.

    The application is not using BirdNET to identify bird
    species. It uses the learned audio representation produced
    by the network as input to the elephant classification models.
    """)

    st.markdown("#### Perch")

    st.markdown("""
    Perch is a pretrained bioacoustic representation model
    used to extract learned features from audio.

    Its embeddings are evaluated alongside the other three
    feature extractors to determine their usefulness for the
    elephant classification tasks.
    """)

    st.markdown("#### Combined Feature Set: All (concat)")

    st.markdown("""
    In addition to evaluating each feature extractor individually,
    the project concatenates the embeddings from all four models
    into a single combined feature vector.

    This combined representation is called **All (concat)**.

    Concatenation allows the classifier to access representations
    generated by all four networks simultaneously.

    The combined feature set may contain complementary information,
    but it also increases dimensionality. Therefore, its performance
    is evaluated empirically rather than assumed to be superior.
    """)

    st.code("""
    VGGish Embedding
          +
    YAMNet Embedding
          +
    BirdNET Embedding
          +
    Perch Embedding
          |
          v
    Concatenated Feature Vector
          |
          v
    Classifier
    """, language="text")

    # ------------------------------------------------------------
    # CLASSIFICATION
    # ------------------------------------------------------------

    st.subheader("4. How the Machine Learning Model Predicts")

    st.markdown("""
    The classification system uses extracted acoustic embeddings
    and annotated labels from the dataset.

    Each recording is associated with contextual and demographic
    annotations. These annotations form the target variables
    that the machine learning algorithms attempt to learn.
    """)

    st.markdown("#### Prediction Tasks")

    st.markdown("""
    **Behaviour:** Predicts the behavioural category associated
    with the recording according to the dataset annotation.

    **Distress:** Predicts the annotated distress category.

    **Age:** Predicts the age category associated with the
    recording according to the dataset annotation.

    **Sex:** Predicts the annotated sex category.
    """)

    st.markdown("#### Classification Algorithms")

    st.markdown("""
    **Logistic Regression**

    Logistic Regression learns relationships between input
    feature values and the target classes. In this project,
    the configured pipeline includes feature scaling and
    class-balanced training.

    **Support Vector Machine (RBF SVM)**

    The Radial Basis Function SVM learns nonlinear decision
    boundaries. The configured evaluation pipeline includes
    feature scaling, PCA and an RBF kernel.

    **Random Forest**

    Random Forest combines predictions from multiple decision
    trees. It can learn nonlinear relationships between
    acoustic embeddings and target labels.

    **Chance Baseline**

    A stratified dummy classifier provides a baseline for
    comparison. It generates predictions according to the
    training class distribution rather than learning
    acoustic relationships.
    """)

    st.markdown("#### How the Training Process Works")

    st.code("""
    Labelled Rumble Recordings
               |
               v
    Extracted Feature Tables
               |
               v
    Merge Audio Features with Labels
               |
               v
    Grouped Train-Test Splitting
               |
               v
    Train Classifiers
               |
               v
    Evaluate Macro-F1 and Balanced Accuracy
               |
               v
    Select Best Combination
               |
               v
    Save Final Model
    """, language="text")

    st.markdown("""
    The classification script evaluates five feature-set choices
    and three non-baseline classifiers across four prediction tasks.

    Five feature-set choices consist of VGGish, YAMNet, BirdNET,
    Perch and All (concat).

    Each feature set is evaluated using Logistic Regression,
    RBF SVM and Random Forest.

    Stratified Group 5-Fold Cross-Validation is repeated using
    three random seeds. Recordings belonging to the same
    recording session are kept together within the same fold
    to reduce data leakage between related recordings.

    Macro-F1 and Balanced Accuracy are used to compare the
    classification combinations.
    """)

    # ------------------------------------------------------------
    # INFERENCE
    # ------------------------------------------------------------

    st.subheader("5. How a New Audio Recording Is Predicted")

    st.markdown("""
    When a new audio recording is uploaded, the application
    does not retrain the models or rerun all classification
    experiments.

    Instead, it follows the inference pipeline:

    1. The uploaded audio is loaded and converted to mono.
    2. The recording is resampled to 4 kHz.
    3. The selected segment is filtered and normalised.
    4. Embeddings are extracted using VGGish, YAMNet,
       BirdNET and Perch.
    5. Each task's saved model specifies the feature set
       that it requires.
    6. The required embedding or concatenated embedding
       is assembled.
    7. The saved classifier predicts the target label.
    8. The application displays the prediction.

    The application uses the selected saved model for each task.
    It does not run all 15 combinations on every uploaded audio.
    """)

    st.code("""
    Uploaded Audio
         |
         v
    Audio Preprocessing
         |
         v
    4 Feature Extractors
         |
         v
    Extract Embeddings
         |
         v
    Saved Task-Specific Models
         |
         v
    Behaviour | Distress | Age | Sex
    """, language="text")

    # ------------------------------------------------------------
    # REPOSITORY FILE EXPLANATION
    # ------------------------------------------------------------

    st.subheader("6. Detailed Explanation of Repository Files")

    st.markdown("#### Main Application Files")

    st.markdown("""
    **app.py**

    The main Streamlit application. It provides the user interface
    for project overview, model evaluation, model comparison,
    visualisation and audio prediction.

    **predict_audio.py**

    The inference pipeline used when a new audio recording
    is uploaded. It prepares the audio, extracts embeddings,
    loads saved classifiers and generates predictions.

    **4_behaviour_classification.py**

    The machine learning experiment script. It prepares the
    labelled data and feature matrices, evaluates feature-set
    and classifier combinations using grouped cross-validation,
    selects the best combinations, generates evaluation outputs
    and saves the final models.

    **csv_to_pdf.py**

    Utility script for generating PDF documents from tabular
    CSV content, as implemented in the repository.
    """)

    st.markdown("#### Jupyter Notebooks")

    st.markdown("""
    **1_feature_extraction_notebook.ipynb**

    Explores audio preprocessing and extraction of pretrained
    acoustic embeddings from the audio recordings.

    **2_call_types_notebook.ipynb**

    Notebook containing analysis related to vocalisation
    and call-type information in the dataset.

    **3_behaviour_demography_notebook.ipynb**

    Combines acoustic feature information with contextual
    and demographic annotations for the analysis and
    classification tasks.
    """)

    st.markdown("#### Data Files")

    st.markdown("""
    **data/elephant_vocalisations.csv**

    Contains vocalisation metadata, including identifiers
    and call-type information used in the analysis.

    **data/elephant_contextual_observations.csv**

    Contains contextual and demographic annotations used
    to construct the labelled classification targets.

    **data/elephant_scripts/**

    Contains reusable project modules for data loading,
    feature extraction, model wrappers, plotting,
    statistics and related analysis utilities.

    **data/elephant_scripts/models/**

    Contains model wrapper code and pretrained model assets
    used to extract embeddings from audio.
    """)

    st.markdown("#### Outputs Folder")

    st.markdown("""
    **outputs/vggish_vocalisation_features.parquet**

    Precomputed VGGish acoustic embeddings.

    **outputs/yamnet_vocalisation_features.parquet**

    Precomputed YAMNet acoustic embeddings.

    **outputs/birdnet_vocalisation_features.parquet**

    Precomputed BirdNET acoustic embeddings.

    **outputs/perch_vocalisation_features.parquet**

    Precomputed Perch acoustic embeddings.

    **outputs/behaviour_classification/best_behaviour_model.joblib**

    Saved selected model bundle for Behaviour prediction.

    **outputs/behaviour_classification/best_distress_model.joblib**

    Saved selected model bundle for Distress prediction.

    **outputs/behaviour_classification/best_age_model.joblib**

    Saved selected model bundle for Age prediction.

    **outputs/behaviour_classification/best_sex_model.joblib**

    Saved selected model bundle for Sex prediction.

    **cv_results.csv**

    Stores the cross-validation results for the evaluated
    feature-set and classifier combinations.

    **prediction_table.csv**

    Stores the out-of-fold prediction information and
    actual labels from the evaluation.

    **confusion_behaviour.png**

    Normalised confusion matrix for the selected Behaviour
    classification model.

    **confusion_distress.png**

    Normalised confusion matrix for the selected Distress
    classification model.

    **confusion_age.png**

    Normalised confusion matrix for the selected Age
    classification model.

    **confusion_sex.png**

    Normalised confusion matrix for the selected Sex
    classification model.
    """)

    st.markdown("#### Reports and Other Repository Files")

    st.markdown("""
    **Elephant_Behaviour_Classification_Report.pdf**

    Classification-related report document included in
    the project repository.

    **Elephant_Prediction_Report.pdf**

    Prediction and inference report document included
    in the project repository.

    **Project_Architecture_and_Roadmap.pdf**

    Project architecture and development roadmap.

    **142512.pdf**

    Additional PDF material included in the repository.
    Its contents should be checked before assigning
    a specific scientific description.

    **audio_dir/**

    Sample audio files bundled for testing and demonstration.

    **README.md**

    Repository introduction, project information and
    setup instructions.

    **requirements.txt, requirements-app.txt,
    requirements-classifier.txt and requirements-inference.txt**

    Dependency specifications for the project and
    associated environments.

    **pyproject.toml and uv.lock**

    Project configuration and dependency-lock information.

    **.gitignore**

    Specifies files and folders that should not be
    tracked by Git.
    """)

    # ------------------------------------------------------------
    # SCIENTIFIC LIMITATIONS
    # ------------------------------------------------------------

    st.subheader("7. Scientific Limitations and Interpretation")

    st.markdown("""
    Scientific literature supports the study of elephant
    vocalisations and their relationship with behavioural
    context. However, these studies do not independently
    validate every prediction generated by this project.

    The model learns patterns associated with the labels
    in the available dataset. Its evaluation results reflect
    performance on the data and validation methodology used
    in this project.

    The predicted category should therefore be interpreted
    as a machine learning prediction rather than a definitive
    biological conclusion.

    Reliable real-world application would require additional
    validation using independent recordings, careful
    annotation, contextual observations and appropriate
    field evaluation.

    The current inference pipeline is designed for rumble
    recordings. It does not independently verify call type,
    and user-selected frequency limits may influence
    the extracted representation.
    """)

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
