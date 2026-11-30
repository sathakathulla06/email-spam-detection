
# ==========================================
# EMAIL SPAM DETECTION - FLASK BACKEND
# KALMAN FILTER, HMM AND DBN
# ==========================================

import re
import joblib
import numpy as np

from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS

# ==========================================
# 1. FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "saved_models" / "spam_detection_models.pkl"

MAX_TOKENS = 40

# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

models = joblib.load(MODEL_PATH)

kalman_observation_model = models["kalman_observation_model"]
kalman_threshold = models["kalman_threshold"]

hmm_model = models["hmm_model"]
hmm_classifier = models["hmm_classifier"]

initial_probabilities = models["initial_probabilities"]
transition_probabilities = models["transition_probabilities"]
class_probabilities = models["class_probabilities"]

print("Spam detection models loaded successfully!")

# ==========================================
# 3. TOKEN FEATURE EXTRACTION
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

# ==========================================
# 4. KALMAN FILTER PREDICTION
# ==========================================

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

    return float(np.clip(estimate, 0, 1))

# ==========================================
# 5. HMM PREDICTION
# ==========================================

def hmm_state_features(sequence):

    state_probabilities = hmm_model.predict_proba(sequence)

    return state_probabilities.mean(axis=0)


def hmm_predict(sequence):

    features = hmm_state_features(sequence).reshape(1, -1)

    prediction = hmm_classifier.predict(features)[0]

    return int(prediction)

# ==========================================
# 6. DBN PREDICTION
# ==========================================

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


def dbn_log_probability(sequence, class_label):

    probability = np.log(
        class_probabilities[class_label]
    )

    probability += np.log(
        initial_probabilities[class_label, sequence[0]]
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

    return float(probability)


def dbn_predict(sequence):

    spam_score = dbn_log_probability(sequence, 1)
    ham_score = dbn_log_probability(sequence, 0)

    return int(spam_score > ham_score)

# ==========================================
# 7. HOME ROUTE
# ==========================================

@app.route("/")
def home():

    return jsonify({
        "message": "Email Spam Detection API is running!",
        "models": ["Kalman Filter", "HMM", "DBN"]
    })

# ==========================================
# 8. EMAIL PREDICTION API
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True)

        if not data or not isinstance(data.get("email"), str):
            return jsonify({
                "error": "Please provide valid email text."
            }), 400

        email_text = data["email"].strip()

        if not email_text:
            return jsonify({
                "error": "Email text cannot be empty."
            }), 400

        # Extract features
        features = token_features(email_text)

        # Kalman Filter
        kalman_score = kalman_filter_predict(features)

        kalman_prediction = int(
            kalman_score >= kalman_threshold
        )

        # HMM
        hmm_prediction = hmm_predict(features)

        # DBN
        dbn_sequence = dbn_token_states(email_text)

        dbn_prediction = dbn_predict(dbn_sequence)

        # Convert predictions into readable labels
        def category(value):
            return "Spam" if value == 1 else "Not Spam"

        return jsonify({

            "status": "success",

            "email": email_text,

            "predictions": {

                "Kalman_Filter": {
                    "prediction": category(kalman_prediction),
                    "score": round(kalman_score, 4),
                    "threshold": float(kalman_threshold)
                },

                "HMM": {
                    "prediction": category(hmm_prediction)
                },

                "DBN": {
                    "prediction": category(dbn_prediction)
                }

            }

        })

    except Exception as error:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed. Check the server logs."
        }), 500

# ==========================================
# 9. RUN FLASK SERVER
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
