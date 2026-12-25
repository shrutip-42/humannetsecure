import requests

# Flask API URL
url = "http://127.0.0.1:5000/scan_qr"

# Upload QR image
files = {
    "file": open("bank_qr.png", "rb")
}

# Send POST request
response = requests.post(url, files=files)

# Print JSON response
print(response.json())