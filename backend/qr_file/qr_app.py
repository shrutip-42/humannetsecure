from flask import Flask, request, jsonify

from flask_cors import CORS

import cv2
import pickle
import pandas as pd

from pyzbar.pyzbar import decode

from qr_feature_extraction import extract_features
from file_detector import check_file

# =========================
# Flask App
# =========================

app = Flask(__name__)

CORS(app)

# =========================
# Load ML Model
# =========================

model = pickle.load(open("qr_model.pkl", "rb"))

# =========================
# Feature Names
# =========================

feature_names = [
    "UsingIP",
    "LongURL",
    "ShortURL",
    "Symbol@",
    "Redirecting//",
    "PrefixSuffix-",
    "SubDomains",
    "HTTPS",
    "HTTPSDomainURL"
]

# =========================
# Suspicious Words
# =========================

suspicious_words = [
    "login",
    "verify",
    "bank",
    "secure",
    "update"
]

# =========================
# Home Route
# =========================

@app.route("/")
def home():

    return "QR Detector Backend Running"

# =========================
# QR Detection Route
# =========================

@app.route("/scan_qr", methods=["POST"])

def scan_qr():

    # Check file exists
    if "file" not in request.files:

        return jsonify({
            "error": "No file uploaded"
        })

    file = request.files["file"]

    # Save uploaded file
    filepath = "uploads/" + file.filename

    file.save(filepath)

    # Read image
    img = cv2.imread(filepath)

    # Decode QR
    decoded_objects = decode(img)

    if not decoded_objects:

        return jsonify({
            "error": "No QR code found"
        })

    # Process first QR
    for obj in decoded_objects:

        # Extract URL
        url = obj.data.decode("utf-8")

        # Extract ML features
        features = extract_features(url)

        # Convert to DataFrame
        features_df = pd.DataFrame(
            [features],
            columns=feature_names
        )

        # ML Prediction
        prediction = model.predict(features_df)

        # Rule-based keyword detection
        keyword_flag = any(
            word in url.lower()
            for word in suspicious_words
        )

        # Final Result
        if prediction[0] == 1 or keyword_flag:

            result = "Phishing Website"

        else:

            result = "Legitimate Website"

        # Return JSON response
        return jsonify({
            "url": url,
            "prediction": int(prediction[0]),
            "result": result
        })

# =========================
# File Detection Route
# =========================
@app.route("/scan_file", methods=["POST"])

def scan_file():

    # Check file uploaded
    if "file" not in request.files:

        return jsonify({
            "error": "No file uploaded"
        })

    file = request.files["file"]

    # Save file
    filepath = "uploads/" + file.filename

    file.save(filepath)

    # Analyze file
    result = check_file(filepath)

    # Return JSON response
    return jsonify(result)

# =========================
# Run Flask Server
# =========================

if __name__ == "__main__":

    app.run(debug=True, port=5001)