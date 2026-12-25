import os

def check_file(filepath):

    filename = os.path.basename(filepath)

    extension = os.path.splitext(filename)[1].lower()

    size_mb = round(
        os.path.getsize(filepath) / (1024 * 1024),
        2
    )

    risk_score = 0

    # =========================
    # Suspicious Extensions
    # =========================

    if extension == ".exe":
        risk_score += 50

    if extension in [".bat", ".vbs", ".ps1", ".js"]:
        risk_score += 40

    # =========================
    # Double Extension
    # =========================

    if filename.count(".") > 1:
        risk_score += 25

    # =========================
    # Suspicious Keywords
    # =========================

    suspicious_words = [
        "hack",
        "crack",
        "keygen",
        "patch",
        "virus",
        "trojan"
    ]

    if any(
        word in filename.lower()
        for word in suspicious_words
    ):
        risk_score += 20

    # =========================
    # Very Large File
    # =========================

    if size_mb > 100:
        risk_score += 10

    # =========================
    # Hidden File
    # =========================

    if filename.startswith("."):
        risk_score += 10

    # =========================
    # Final Result
    # =========================

    if risk_score >= 50:
        result = "HIGH RISK"

    elif risk_score >= 20:
        result = "SUSPICIOUS"

    else:
        result = "SAFE"

    return {

        "filename": filename,

        "extension": extension,

        "size_mb": size_mb,

        "risk_score": risk_score,

        "result": result
    }