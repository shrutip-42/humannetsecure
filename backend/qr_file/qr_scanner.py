import cv2
from pyzbar.pyzbar import decode

img = cv2.imread("google_qr.png")

decoded_objects = decode(img)

for obj in decoded_objects:
    qr_data = obj.data.decode("utf-8")

    print("QR Data: ",qr_data)