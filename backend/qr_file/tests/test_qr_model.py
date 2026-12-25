import pickle
import pandas as pd

from qr_feature_extraction import extract_features

model = pickle.load(open("qr_model.pkl", "rb"))

url = "http://192.168.1.1/@login-bank-security-update.com"

features = extract_features(url)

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

# Convert to DataFrame
features_df = pd.DataFrame([features], columns=feature_names)

prediction = model.predict(features_df)

print(prediction)
print(features)

if prediction[0] == 1:
    print("Phishing Website")

else:
    print("Legitimate Website")