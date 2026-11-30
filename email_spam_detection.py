
# ==========================================
# EMAIL SPAM DETECTION
# KALMAN FILTER, HMM AND DBN
# ==========================================

import re
import warnings
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MAX_TOKENS = 40

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("Loading Email Spam Dataset...")

data = pd.read_csv(BASE_DIR / "email_spam_dataset.csv")

X = data["email_text"].fillna("").astype(str)
y = data["label"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nDataset loaded successfully!")
print("Total emails:", len(data))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# 2. TOKEN FEATURE EXTRACTION
# ==========================================

def get_tokens(email):

    tokens = re.findall(r"\S+", email)

    if not tokens:
        tokens = ["empty"]

    return tokens[:MAX_TOKENS]


def token_features(email):

    tokens = get_tokens(email)

    observations = []

    for token in tokens:

        length = len(token)

        uppercase_ratio = (
            sum(char.isupper() for char in token)
            / max(length, 1)
        )

        digit_ratio = (
            sum(char.isdigit() for char in token)
            / max(length, 1)
        )

        special_ratio = (
            sum(not char.isalnum() for char in token)
            / max(length, 1)
        )

        url_indicator = int(
            "http://" in token.lower()
            or "https://" in token.lower()
            or "www." in token.lower()
        )

        observations.append([
            min(length, 30) / 30,
            uppercase_ratio,
            digit_ratio,
            special_ratio,
            url_indicator
        ])

    return np.asarray(observations, dtype=float)


X_train_sequences = [
    token_features(email) for email in X_train
]

X_test_sequences = [
    token_features(email) for email in X_test
]

# ==========================================
# 3. KALMAN FILTER
# ==========================================

print("\nTraining Kalman Filter...")

# Learn an observation model using training tokens.
# Each token inherits its email's training label.

rng = np.random.default_rng(RANDOM_STATE)

token_training_data = []
token_training_labels = []

for sequence, label in zip(X_train_sequences, y_train):

    token_training_data.extend(sequence)
    token_training_labels.extend(
        [label] * len(sequence)
    )

token_training_data = np.asarray(token_training_data)
token_training_labels = np.asarray(token_training_labels)

# Limit training observations for efficiency.

if len(token_training_labels) > 200000:

    selected = rng.choice(
        len(token_training_labels),
        size=200000,
        replace=False
    )

    token_training_data = token_training_data[selected]
    token_training_labels = token_training_labels[selected]

# Train a supervised observation model.

kalman_observation_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=300,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
)

kalman_observation_model.fit(
    token_training_data,
    token_training_labels
)

print("Kalman observation model trained!")


# Apply a scalar Kalman Filter to sequential
# token-level spam probability observations.

def kalman_filter_predict(sequence):

    observations = kalman_observation_model.predict_proba(
        sequence
    )[:, 1]

    estimate = 0.5
    uncertainty = 1.0

    process_noise = 0.03
    measurement_noise = 0.15

    for measurement in observations:

        predicted_estimate = estimate

        predicted_uncertainty = (
            uncertainty + process_noise
        )

        kalman_gain = (
            predicted_uncertainty
            / (predicted_uncertainty + measurement_noise)
        )

        estimate = (
            predicted_estimate
            + kalman_gain
            * (measurement - predicted_estimate)
        )

        uncertainty = (
            (1 - kalman_gain)
            * predicted_uncertainty
        )

    return np.clip(estimate, 0, 1)


kalman_train_scores = np.array([
    kalman_filter_predict(sequence)
    for sequence in X_train_sequences
])

kalman_test_scores = np.array([
    kalman_filter_predict(sequence)
    for sequence in X_test_sequences
])

# Select threshold using training data only.

thresholds = np.linspace(0.05, 0.95, 91)

kalman_threshold = max(
    thresholds,
    key=lambda threshold: f1_score(
        y_train,
        (kalman_train_scores >= threshold).astype(int),
        zero_division=0
    )
)

kalman_predictions = (
    kalman_test_scores >= kalman_threshold
).astype(int)

print("Kalman Filter completed!")
print("Selected threshold:", round(kalman_threshold, 3))

# ==========================================
# 4. HIDDEN MARKOV MODEL
# SINGLE SHARED GAUSSIAN HMM
# ==========================================

print("\nTraining Hidden Markov Model...")

# Select a stratified subset of training sequences
# for efficient HMM training.

hmm_indices = []

for class_label in [0, 1]:

    class_indices = np.where(
        y_train.to_numpy() == class_label
    )[0]

    selected_indices = rng.choice(
        class_indices,
        size=min(1500, len(class_indices)),
        replace=False
    )

    hmm_indices.extend(selected_indices)

hmm_training_sequences = [
    X_train_sequences[i] for i in hmm_indices
]

hmm_lengths = [
    len(sequence)
    for sequence in hmm_training_sequences
]

hmm_training_data = np.vstack(
    hmm_training_sequences
)

# One shared HMM with three hidden states.

hmm_model = GaussianHMM(
    n_components=3,
    covariance_type="diag",
    n_iter=100,
    random_state=RANDOM_STATE,
    min_covar=0.01
)

hmm_model.fit(
    hmm_training_data,
    hmm_lengths
)

print("Shared HMM trained!")


# Extract hidden-state occupancy probabilities.

def hmm_state_features(sequence):

    state_probabilities = hmm_model.predict_proba(sequence)

    return state_probabilities.mean(axis=0)


hmm_train_features = np.vstack([
    hmm_state_features(sequence)
    for sequence in X_train_sequences
])

hmm_test_features = np.vstack([
    hmm_state_features(sequence)
    for sequence in X_test_sequences
])

# Supervised classifier learns the relationship
# between hidden-state patterns and email labels.

hmm_classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
)

hmm_classifier.fit(
    hmm_train_features,
    y_train
)

hmm_predictions = hmm_classifier.predict(
    hmm_test_features
)

print("HMM completed!")

# ==========================================
# 5. DYNAMIC BAYESIAN NETWORK
# ==========================================

print("\nTraining Dynamic Bayesian Network...")

# Represent each token using a categorical state.

# State structure:
# Token length category: 0-3
# Uppercase indicator: 0-1
# Digit indicator: 0-1
# Special character indicator: 0-1

# Total possible states = 4 * 2 * 2 * 2 = 32

NUM_STATES = 32


def dbn_token_states(email):

    tokens = get_tokens(email)

    states = []

    for token in tokens:

        length_category = min(len(token) // 5, 3)

        uppercase = int(
            any(char.isupper() for char in token)
        )

        digit = int(
            any(char.isdigit() for char in token)
        )

        special = int(
            any(not char.isalnum() for char in token)
        )

        state = (
            length_category * 8
            + uppercase * 4
            + digit * 2
            + special
        )

        states.append(state)

    return states


dbn_train_sequences = [
    dbn_token_states(email) for email in X_train
]

dbn_test_sequences = [
    dbn_token_states(email) for email in X_test
]

# Bayesian network structure:
#
# Class -> First Token State
# Class + Previous Token State -> Current Token State
#
# This creates a temporal dependency between
# consecutive token observations.

initial_counts = np.ones((2, NUM_STATES))

transition_counts = np.ones(
    (2, NUM_STATES, NUM_STATES)
)

class_counts = np.bincount(
    y_train.to_numpy(),
    minlength=2
)

# Learn initial and transition probabilities.

for sequence, label in zip(
    dbn_train_sequences,
    y_train
):

    initial_counts[label, sequence[0]] += 1

    for previous_state, current_state in zip(
        sequence[:-1],
        sequence[1:]
    ):

        transition_counts[
            label,
            previous_state,
            current_state
        ] += 1


# Calculate conditional probabilities.

initial_probabilities = (
    initial_counts
    / initial_counts.sum(axis=1, keepdims=True)
)

transition_probabilities = (
    transition_counts
    / transition_counts.sum(axis=2, keepdims=True)
)

class_probabilities = (
    class_counts / class_counts.sum()
)

print("DBN probability tables learned!")


# Calculate sequence likelihood using
# the temporal Bayesian network.

def dbn_log_probability(sequence, class_label):

    probability = np.log(
        class_probabilities[class_label]
    )

    probability += np.log(
        initial_probabilities[
            class_label, sequence[0]
        ]
    )

    for previous_state, current_state in zip(
        sequence[:-1],
        sequence[1:]
    ):

        probability += np.log(
            transition_probabilities[
                class_label,
                previous_state,
                current_state
            ]
        )

    return probability


def dbn_predict(sequence):

    spam_score = dbn_log_probability(
        sequence, 1
    )

    ham_score = dbn_log_probability(
        sequence, 0
    )

    return int(spam_score > ham_score)


dbn_predictions = np.array([
    dbn_predict(sequence)
    for sequence in dbn_test_sequences
])

print("DBN completed!")

# ==========================================
# 6. MODEL EVALUATION
# ==========================================

print("\nEvaluating All Three Algorithms...")

models = {
    "Kalman Filter": kalman_predictions,
    "HMM": hmm_predictions,
    "DBN": dbn_predictions
}

results = []

prediction_data = pd.DataFrame({
    "email_text": X_test.to_numpy(),
    "actual_label": y_test.to_numpy()
})

for model_name, predictions in models.items():

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        zero_division=0
    )

    results.append({
        "Algorithm": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    prediction_data[
        model_name.replace(" ", "_") + "_Prediction"
    ] = predictions

    print("\n", model_name)

    print("Accuracy :", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall   :", round(recall * 100, 2), "%")
    print("F1 Score :", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test, predictions
        )
    )

# ==========================================
# 7. SAVE MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="F1_Score",
    ascending=False
)

comparison.to_csv(
    BASE_DIR / "model_comparison.csv",
    index=False
)

# ==========================================
# 8. SAVE EMAIL PREDICTIONS
# ==========================================

prediction_data["Actual_Category"] = (
    prediction_data["actual_label"]
    .map({
        0: "Not Spam",
        1: "Spam"
    })
)

prediction_data.to_csv(
    BASE_DIR / "email_spam_test_predictions.csv",
    index=False
)

# ==========================================
# 9. FINAL RESULTS
# ==========================================

print("\n====================================")
print("EMAIL SPAM DETECTION RESULTS")
print("====================================")

print("\nMODEL COMPARISON:")
print(comparison.to_string(index=False))

best_model = comparison.iloc[0]["Algorithm"]

print("\nBest performing algorithm:", best_model)

print("\nFiles saved successfully!")
print("1. model_comparison.csv")
print("2. email_spam_test_predictions.csv")

print("\nEMAIL SPAM DETECTION COMPLETED!")

# SAVE TRAINED MODELS

MODEL_DIR = BASE_DIR / "saved_models"

MODEL_DIR.mkdir(exist_ok=True)

model_data = {
    "kalman_observation_model": kalman_observation_model,
    "kalman_threshold": kalman_threshold,
    "hmm_model": hmm_model,
    "hmm_classifier": hmm_classifier,
    "initial_probabilities": initial_probabilities,
    "transition_probabilities": transition_probabilities,
    "class_probabilities": class_probabilities
}

joblib.dump(
    model_data,
    MODEL_DIR / "spam_detection_models.pkl"
)

print("Trained models saved successfully!")
