import requests

url = "http://127.0.0.1:5001/scan_file"

files = {
    "file": open("test1.exe", "rb")
}

response = requests.post(url, files=files)

print(response.json())