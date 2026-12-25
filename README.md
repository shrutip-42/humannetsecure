# HumanNetSecure

A cybersecurity web platform that helps users check suspicious **links, QR codes, files and images**, and test how aware they are of common online threats.

Built as a team project (3 members) for our B.Tech Data Science major project at Usha Mittal Institute of Technology. Project period :  January 2026 – December 2026.

## Modules

| # | Module | How it works |
|---|--------|--------------|
| 1 | Phishing URL detection | Random Forest classifier on 9 URL-based features |
| 2 | Human-error awareness quiz | MCQ questionnaire (JavaScript) that scores how digitally aware a user is |
| 3 | QR code analysis | Decodes the QR image, extracts the URL, and runs it through the same phishing model as module 1 |
| 4 | File analysis | Rule-based (if/else) risk scoring from file metadata; it does not inspect file contents |
| 5 | Deepfake detection | EfficientNet-B0 (PyTorch) fine-tuned to classify real vs. fake face images |

## Team

A team project of 3 members.

| Member | Responsibilities |
|--------|------------------|
| Shruti Poojary | Dataset collection and model training (phishing/QR Random Forest; deepfake EfficientNet-B0 experiments); Flask APIs for URL, QR and file analysis; About Us page (HTML/CSS) |
| Amrita Samanta | Frontend (HTML, CSS, JavaScript), including the awareness quiz |
| Gurleen Kaur | Deepfake detection API (FastAPI); project reports and documentation |

Parts of the code were written with AI assistance; I reviewed and understand the modules I built.

## Results

### Phishing URL / QR model (Random Forest, 100 trees)

Trained on a feature table of 11,054 rows (9 URL features + label), 80/20 stratified split (8,843 train / 2,211 test).

| Metric | Value |
|--------|-------|
| Accuracy | 91.27% |
| Precision (weighted) | 91.30% |
| Recall (weighted) | 91.27% |
| F1-score (weighted) | 91.25% |
| ROC-AUC | 0.9612 |

Labels follow the dataset: `-1` = phishing, `1` = legitimate. Confusion matrix (rows = true class, columns = predicted class):

|  | Predicted phishing | Predicted legitimate |
|--|--------------------|----------------------|
| **Actual phishing** | 860 | 119 |
| **Actual legitimate** | 74 | 1158 |

Per class: phishing recall 0.88 (860 of 979), legitimate recall 0.94 (1158 of 1232).

Plots are in [`backend/qr_file/results/`](backend/qr_file/results/).

### Real-world check on live URLs (small sample)

The 91% above is measured on the dataset's own held-out rows. As a separate check, I ran 29 well-known legitimate URLs and 31 phishing URLs from PhishTank (as text only; never opened) through the full pipeline.

| Pipeline | Legitimate URLs correct (of 29) | Phishing URLs caught (of 31) |
|----------|--------------------------------|------------------------------|
| Model alone, features in the dataset's convention | 29 | 1 |
| Model + keyword rule | 24 (5 false alarms) | 2 |

- The 5 false alarms were official `*.bank.in` bank domains, flagged only because the URL contains the word "bank".
- Earlier versions of my feature extractor used the opposite sign convention from the dataset (1 = risky instead of 1 = safe) and the prediction check was reversed to compensate. That version caught 16 of 31, but I traced this to behaving like a simple rule (hyphen in the domain, `http://`, or an IP address), not to the model. I fixed the extractor to follow the dataset's convention.
- Most missed phishing URLs use `https://` and a clean-looking domain, so their 9-feature vector is identical to that of legitimate sites such as ajio.com; the model cannot tell them apart.

### Deepfake model (EfficientNet-B0, PyTorch)

Fine-tuned on a 42K-image subset of the FaceForensics dataset (30K train / 6K validation / 6K test), sampled from about 196K images. Test set is balanced (3,000 real, 3,000 fake).

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Fake | 0.85 | 0.95 | 0.89 |
| Real | 0.94 | 0.83 | 0.88 |
| **Accuracy** | | | **0.89** |

**Data checks:** The original 42K-image subset from the FaceForensics dataset was checked for duplicate images across the training, validation, and testing sets. SHA-256 hashing was used to identify exact duplicate files, while perceptual hashing (pHash) and image similarity checks were used to identify near-duplicates. A total of 104 images were identified for replacement. These affected images were replaced with new samples from the larger dataset pool, bringing the detected cross-split duplicates to zero after the cleaning process.

**Training notes:** AdamW (learning rate 1e-4), batch size 32, 224×224 input, 10 epochs (training was resumed from a checkpoint part-way). The saved file holds the **final-epoch weights**: the first training script overwrote the "best" checkpoint after every epoch, so it is not the lowest-validation-loss epoch (validation loss rose from about 0.075 to about 0.099 in later epochs).

**A second model (GRAVEX-42K, mixed real and AI-generated sources)** reached 94.8% accuracy on its own test split. A pHash audit found 63,030 near-duplicate pairs across the train, validation and test splits (7,429 with identical hashes), so that number is not leakage-free. It is kept as an experiment and is not used by the website.

### External test: 24 face images (12 real, 12 AI-generated)

Real photos: phone photos and stock photos of adults. AI images: generated with several public tools. The "uncropped" rows match what the web app does; "face-cropped" uses an OpenCV Haar-cascade crop like the training data.

| Model / input | AUC | Real flagged as fake | AI images caught |
|---------------|-----|----------------------|------------------|
| Deployed model, uncropped | 0.785 | 1 of 12 | 3 of 12 |
| Deployed model, face-cropped | 0.688 | 7 of 12 | 9 of 12 |
| GRAVEX model, uncropped | 0.333 | 9 of 12 | 5 of 12 |
| GRAVEX model, face-cropped | 0.306 | 3 of 12 | 1 of 12 |

- With 12 + 12 images, the uncertainty on an AUC is about ±0.1, so these are signals, not proofs.
- The deployed model mostly says "real" with extreme confidence (most scores are near 0), so its AUC reflects ordering among tiny probabilities; in practice it missed 9 of 12 AI images.
- The GRAVEX model scored below chance in both modes.
- Results changed a lot with face cropping, so pre-processing matters a great deal for these models.
- Real files were JPEG and most AI files were PNG, which could act as a hidden cue.

## Tech stack

Python, scikit-learn, PyTorch, Flask (URL, QR and file backends), OpenCV, pyzbar, HTML, CSS, JavaScript.

## Project structure

```
HumanNetSecure/
├── backend/
│   ├── deepfake/        # FastAPI app for deepfake detection (main.py, requirements.txt, eval_deepfake.py)
│   ├── phishing/        # Flask app for phishing URL detection (port 5000)
│   └── qr_file/         # Flask app for QR + file analysis (port 5001), training script, tests/, results/
├── frontend/            # Web interface (HTML, CSS, JavaScript)
├── .gitignore
└── README.md
```

## How to run

> Model and dataset files are **not** included in this repository (see below).

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r backend/deepfake/requirements.txt
pip install -r backend/phishing/requirements.txt
pip install -r backend/qr_file/requirements.txt

# 3. Start a backend (example)
cd backend/qr_file
python qr_app.py                 # Flask, runs on http://127.0.0.1:5001 (phishing app.py runs on port 5000)
```

Then open the frontend files in a browser. The frontend communicates with the backend applications through HTTP API requests:

- Flask phishing URL backend: Port 5000
- Flask QR and file analysis backend: Port 5001
- FastAPI deepfake image detection backend: Port 8000

The frontend sends user inputs to the corresponding backend, which processes the input and returns the analysis results for display.

## Datasets and model files

Not committed (size and licensing). To reproduce:
- **Phishing/QR features:** [Phishing Website Detector (Kaggle)](https://www.kaggle.com/datasets/eswarchandt/phishing-website-detector), 30 features; I used 9 URL-based ones. Place the file at `backend/qr_file/` and run `train_qr_model.py` to generate `qr_model.pkl`.
- **Deepfake (deployed model):** [Deepfake and Real Images (Kaggle)](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images). **Experimental model:** [200K Real vs AI Visuals (Kaggle)](https://www.kaggle.com/datasets/muhammadbilal6305/200k-real-vs-ai-visuals-by-mbilal). The training subset was prepared from the larger image dataset and divided into training, validation, and testing sets. **Model weights:** Trained model weights are not included in this repository because of their file size. Researchers and developers interested in obtaining the deepfake model weights can contact the project team at humannetsecure62@gmail.com.

**Security note:** `.pkl` files can run code when loaded. Only load pickle files you created yourself or trust.

## Limitations

- **File analysis is the weakest module.** It uses fixed rules on file metadata and cannot read file contents; for example, it rated an `.exe` as risky (75%) and a PDF as safe, based only on those rules.
- **The deepfake models are narrow and unreliable on modern AI-generated images.** On my 24-image external test the deployed model caught 3 of 12 AI images, and the experimental GRAVEX model scored below chance (AUC 0.31 to 0.33). Both output extreme probabilities, so confidence is not a reliable signal. The app should say "no manipulation detected" rather than "authentic".
- **Results depend heavily on pre-processing.** Face-cropping the same images changed the deployed model's false alarms from 1 of 12 to 7 of 12.
- **Test results are on the same dataset distribution as training**, so real-world performance is likely lower.
- **Duplicate checks do not group frames by source video or person**, so related frames may still appear across splits.
- **The URL model only sees URL text.** The dataset's strongest signals (domain age, DNS record, web traffic, certificate details) need network lookups, so I used 9 string-based features. On live PhishTank URLs it caught 1 of 31 (see above). The feature-importance plot shows `HTTPS` at about 0.72, and I compute it as "URL starts with https", which is an approximation of the dataset's definition.
- **The keyword rule is crude.** It flags any URL containing `login`, `verify`, `bank`, `secure` or `update`, which wrongly flagged 5 of 29 legitimate bank URLs in my test.
- **Small test set.** 60 URLs is too few for reliable conclusions, and the phishing sample came from a single feed.
- The awareness quiz is a simple questionnaire, not a validated assessment.

## What I would improve

- Retrain the URL model on lexical URL features from a larger, up-to-date URL dataset, and split train/test by domain.
- Replace the hard keyword rule with a 3-level output (Safe / Suspicious / Phishing).
- Add content-based file analysis (e.g. static analysis of PDFs and executables).
- Train the deepfake model on images from newer generators, split data by video/identity, keep only the best-validation checkpoint, and test on a larger external set (at least 100 real and 100 AI images).
- Add authentication, input validation and tests for every endpoint.

## Credits

Dataset credits: Refer to the original Kaggle dataset pages linked above for the dataset authors and licensing information. Frontend and deepfake backend development were contributed by the respective teammates, as listed above.