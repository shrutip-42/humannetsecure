from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd

from qr_feature_extraction import extract_features

app = Flask(__name__)
CORS(app)

model = pickle.load(open("qr_model.pkl", "rb"))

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

# Same keyword check used in the QR module
suspicious_words = [
    "login", "verify", "bank", "secure", "update"
]


@app.route("/")
def home():
    return "HumanNet Secure Phishing URL Backend Running"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        url = data.get("url", "").strip()

        if not url:
            return jsonify({"error": "Please enter a URL"}), 400

        features = extract_features(url)

        features_df = pd.DataFrame(
            [features],
            columns=feature_names
        )

        # Predict using the existing QR model
        prediction = int(model.predict(features_df)[0])

        # Same additional keyword rule as the QR module
        keyword_flag = any(
            word in url.lower()
            for word in suspicious_words
        )

        if prediction == 1 or keyword_flag:
            result = "Phishing Website"
        else:
            result = "Legitimate Website"

        print("URL:", url)
        print("Features:", features)
        print("Model prediction:", prediction)
        print("Final result:", result)

        return jsonify({
            "prediction": result
        })

    except Exception as e:
        print("Prediction error:", str(e))
        return jsonify({
            "error": "Unable to analyse this URL. Please check the backend."
        }), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)