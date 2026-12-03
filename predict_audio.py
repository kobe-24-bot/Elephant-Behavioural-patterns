"""
Inference for the rumble-only elephant behaviour/demography models.

This follows the repository's 1_feature_extraction_notebook.ipynb preprocessing:
mono audio at 4 kHz -> bandpass -> selected segment -> centred zero-padding ->
peak normalisation -> bandpass again -> pretrained CNN embeddings -> mean pooling.

IMPORTANT:
- Upload an isolated rumble clip, or specify its start/end times.
- The original training data used annotated low/high frequency limits. For a new
clip those limits are not known automatically, so the app asks the user for them.
- Predictions are only supported for rumble clips, matching model training.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile

import joblib
import librosa
import numpy as np
import pandas as pd
import scipy.signal

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "data"))

from elephant_scripts.models import BirdNET, Perch, VGGish, YAMNet

SAMPLE_RATE = 4000
MODEL_CLASSES = {
    "VGGish": VGGish,
    "YAMNet": YAMNet,
    "BirdNET": BirdNET,
    "Perch": Perch,
}
TASK_FILES = {
    "Behaviour": "best_behaviour_model.joblib",
    "Distress": "best_distress_model.joblib",
    "Age": "best_age_model.joblib",
    "Sex": "best_sex_model.joblib",
}


def _bandpass(wav: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
    nyquist = SAMPLE_RATE / 2

    if not (0 < low_hz < high_hz < nyquist):
        raise ValueError(
            f"Frequency limits must satisfy 0 < low < high < {nyquist:g} Hz."
        )

    sos = scipy.signal.butter(
        5,
        [low_hz, high_hz],
        fs=SAMPLE_RATE,
        btype="band",
        output="sos",
    )

    filtered = scipy.signal.sosfilt(sos, wav)
    return np.asarray(filtered, dtype=np.float32)

def _load_and_prepare_audio(
    audio_path: str | Path,
    start_time: float,
    end_time: float | None,
    low_hz: float,
    high_hz: float,
    window_size: float,
) -> tuple[np.ndarray, float]:
    # Same audio loading convention as the repository helper: mono, resampled to 4 kHz.
    wav, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    duration_total = len(wav) / SAMPLE_RATE

    if end_time is None:
        end_time = duration_total
    if start_time < 0 or end_time <= start_time or end_time > duration_total + 1e-3:
        raise ValueError(f"Choose a valid segment between 0 and {duration_total:.2f} seconds.")

    # The training notebook filters the complete file before extracting the annotated call.
    wav = _bandpass(wav, low_hz, high_hz)
    segment = wav[int(start_time * SAMPLE_RATE):min(len(wav), int(end_time * SAMPLE_RATE))]
    if len(segment) == 0:
        raise ValueError("The selected audio segment is empty.")

    vocalisation_duration = len(segment) / SAMPLE_RATE
    # Same padding logic as zero_pad() in elephant_scripts/feature_extraction.py.
    n_windows = int(np.ceil(vocalisation_duration / window_size))
    target_length = max(1, int(n_windows * window_size * SAMPLE_RATE))
    padding = max(0, target_length - len(segment))
    left = padding // 2
    padded = np.pad(segment, (left, padding - left))

    peak = float(np.max(np.abs(padded)))
    if peak <= 0:
        raise ValueError("The selected audio segment is silent.")
    normalised = padded * (1.0 / peak)

    # Reapply the same bandpass filter after normalisation.
    normalised = _bandpass(normalised, low_hz, high_hz)
    return normalised.astype(np.float32), vocalisation_duration


def extract_embedding(
    audio_path: str | Path,
    extractor_name: str,
    start_time: float = 0.0,
    end_time: float | None = None,
    low_hz: float = 20.0,
    high_hz: float = 1000.0,
) -> tuple[np.ndarray, float]:
    if extractor_name not in MODEL_CLASSES:
        raise ValueError(f"Unknown extractor: {extractor_name}")

    model_class = MODEL_CLASSES[extractor_name]
    # Repository notebook scales the model's native window to the 4 kHz waveform.
    window_size = model_class.window_size * model_class.samplerate / SAMPLE_RATE

    wav, duration = _load_and_prepare_audio(
        audio_path, start_time, end_time, low_hz, high_hz, window_size
    )

    model = model_class()
    # Same model.extract_features() call and mean pooling as the feature notebook.
    embeddings = np.asarray(model.extract_features(wav))
    if embeddings.ndim == 1:
        mean_embedding = embeddings
    else:
        mean_embedding = embeddings.mean(axis=0)

    return mean_embedding.astype(np.float32), duration


def predict_call_type(
    audio_path: str | Path,
    model_path: str | Path = "outputs/call_type_model.joblib",
    start_time: float = 0.0,
    end_time: float | None = None,
    low_hz: float = 20.0,
    high_hz: float = 1000.0,
) -> tuple[str, float, dict]:
    """
    Predict whether an uploaded elephant audio recording is
    Rumble, Roar or Trumpet.

    The saved bundle must contain:
    - extractor_name
    - scaler
    - reducer
    - model
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Call-type model not found: {model_path}. "
            "Train and save the model using 2_call_types_notebook.ipynb."
        )

    # Load the saved call-type model bundle
    bundle = joblib.load(model_path)

    required_keys = ["extractor_name", "scaler", "reducer", "model"]

    missing_keys = [
        key for key in required_keys if key not in bundle
    ]

    if missing_keys:
        raise ValueError(
            f"Call-type model bundle is missing: {missing_keys}"
        )

    extractor_name = bundle["extractor_name"]
    scaler = bundle["scaler"]
    reducer = bundle["reducer"]
    classifier = bundle["model"]

    # Extract audio embedding using the selected pretrained extractor
    embedding, duration = extract_embedding(
        audio_path=audio_path,
        extractor_name=extractor_name,
        start_time=start_time,
        end_time=end_time,
        low_hz=low_hz,
        high_hz=high_hz,
    )

    # Convert embedding into the shape expected by sklearn
    features = embedding.reshape(1, -1)

    # Apply the same fitted preprocessing used during training
    scaled_features = scaler.transform(features)
    reduced_features = reducer.transform(scaled_features)

    # Predict call type
    prediction = str(classifier.predict(reduced_features)[0])

    # Calculate confidence if the classifier supports probabilities
    confidence = None

    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(reduced_features)[0]
        confidence = float(np.max(probabilities))

    details = {
        "extractor": extractor_name,
        "duration_seconds": float(duration),
        "confidence": confidence,
    }

    return prediction, confidence, details

def predict_rumble(
    audio_path: str | Path,
    results_dir: str | Path = "outputs/behaviour_classification",
    start_time: float = 0.0,
    end_time: float | None = None,
    low_hz: float = 20.0,
    high_hz: float = 1000.0,
) -> tuple[dict, dict]:
    """
    Extract all four embedding types once, then use each saved task model's
    own feature_set to construct the exact feature vector expected by it.
    """
    results_dir = Path(results_dir)
    loaded = {}
    for task, filename in TASK_FILES.items():
        model_path = results_dir / filename
        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing {model_path}. Run 4_behaviour_classification.py first."
            )
        loaded[task] = joblib.load(model_path)

    # Extractors are run once each; models may be downloaded/loaded on first use.
    embeddings = {}
    duration: float=0.0
    for extractor_name in MODEL_CLASSES:
        emb, duration = extract_embedding(
            audio_path, extractor_name, start_time, end_time, low_hz, high_hz
        )
        embeddings[extractor_name] = emb

    results = {}
    metadata = {}
    for task, bundle in loaded.items():
        feature_set = bundle["feature_set"]
        if feature_set == "All (concat)":
            vector = np.concatenate([embeddings[n] for n in MODEL_CLASSES])
        elif feature_set in embeddings:
            vector = embeddings[feature_set]
        else:
            raise ValueError(f"Unsupported saved feature set for {task}: {feature_set}")

        # The behaviour script explicitly keeps only columns named feature_*;
        # duration is present in the original parquet but excluded from model training.
        vector = vector.astype(np.float32).reshape(1, -1)
        expected = getattr(bundle["model"], "n_features_in_", vector.shape[1])
        if vector.shape[1] != expected:
            raise ValueError(
                f"{task}: generated {vector.shape[1]} features but saved model expects "
                f"{expected}. This indicates a feature extraction/model version mismatch."
            )

        prediction = bundle["model"].predict(vector)[0]
        results[task] = str(prediction)
        metadata[task] = {
            "feature_set": feature_set,
            "classifier": type(bundle["model"]).__name__,
            "prediction": str(prediction),
        }

    return results, {
        "duration_seconds": float(duration),
        "tasks": metadata,
    }
