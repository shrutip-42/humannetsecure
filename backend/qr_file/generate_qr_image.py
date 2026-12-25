import qrcode

url = "http://192.168.1.1/@login-bank-security-update.com"

img = qrcode.make(url)

img.save("bank_qr.png")

print("QR Generated")