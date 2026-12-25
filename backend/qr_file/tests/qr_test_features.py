from qr_feature_extraction import extract_features

url = "https://bit.ly/login-bank"

features = extract_features(url)

print(features)