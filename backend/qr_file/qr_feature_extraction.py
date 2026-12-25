import re
from urllib.parse import urlparse

def extract_features(url):
    # Dataset convention: 1 = looks legitimate, -1 = looks phishing, 0 = suspicious
    domain = urlparse(url).netloc
    f = []
    f.append(-1 if re.search(r'(\d{1,3}\.){3}\d{1,3}', url) else 1)       # UsingIP
    n = len(url)
    f.append(1 if n < 54 else (0 if n <= 75 else -1))                     # LongURL
    shorteners = ["bit.ly", "goo.gl", "tinyurl", "t.co", "ow.ly"]
    f.append(-1 if any(s in url for s in shorteners) else 1)              # ShortURL
    f.append(-1 if "@" in url else 1)                                     # Symbol@
    f.append(-1 if url.rfind("//") > 7 else 1)                            # Redirecting//
    f.append(-1 if "-" in domain else 1)                                  # PrefixSuffix-
    dots = domain.replace("www.", "").count(".")                          # SubDomains
    f.append(1 if dots <= 1 else (0 if dots == 2 else -1))
    f.append(1 if url.startswith("https://") else -1)                     # HTTPS (approximation)
    f.append(-1 if "https" in domain else 1)                              # HTTPSDomainURL
    return f