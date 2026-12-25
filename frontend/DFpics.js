async function scanFile() {

    const fileInput =
        document.getElementById("fileInput");

    const result =
        document.getElementById("fakeResult");

    const authenticityResult =
        document.getElementById("authenticityResult");

    const confidenceResult =
        document.getElementById("confidenceResult");

    const fileNameResult =
        document.getElementById("fileNameResult");

    const fileTypeResult =
        document.getElementById("fileTypeResult");

    const statusResult =
        document.getElementById("statusResult");


    // =====================================
    // CHECK IMAGE
    // =====================================

    if (!fileInput || fileInput.files.length === 0) {

        alert("Please select an image first.");

        return;
    }


    const file = fileInput.files[0];


    // =====================================
    // SHOW SCANNING
    // =====================================

    result.innerHTML = `
        <h3>Deepfake Detection</h3>
        <p>Analyzing image...</p>
    `;


    authenticityResult.textContent = "Analyzing...";
    confidenceResult.textContent = "Analyzing...";
    fileNameResult.textContent = file.name;
    fileTypeResult.textContent = file.type || "Image";
    statusResult.textContent = "Scanning...";


    // =====================================
    // FORM DATA
    // =====================================

    const formData = new FormData();

    formData.append("file", file);


    try {

        // =====================================
        // SEND TO FASTAPI
        // =====================================

        const response = await fetch(
            "http://127.0.0.1:8000/predict",
            {
                method: "POST",
                body: formData
            }
        );


        if (!response.ok) {

            throw new Error(
                "Server error: " + response.status
            );
        }


        // =====================================
        // GET BACKEND RESULT
        // =====================================

        const data =
            await response.json();


        console.log(
            "Backend result:",
            data
        );


        // =====================================
        // PREDICTION
        // =====================================

        const modelPrediction =
            String(data.prediction)
                .toLowerCase();


        let prediction;
        let assessment;


        if (
            modelPrediction === "fake" ||
            modelPrediction === "deepfake"
        ) {

            prediction =
                "Deepfake Image";

            assessment =
                "Likely AI-generated or manipulated.";

        }

        else {

            prediction =
                "Real Image";

            assessment =
                "Likely authentic/ No manipulation detected.";
        }


        // =====================================
        // CONFIDENCE
        // =====================================

        const confidence =
            Number(data.confidence).toFixed(2);


        // =====================================
        // MAIN RESULT
        // =====================================

        result.innerHTML = `

            <h3>Deepfake Detection Result</h3>

            <p>
                Prediction: ${prediction}
            </p>

            <p>
                Confidence: ${confidence}%
            </p>

            <p>
                Assessment: ${assessment}
            </p>

        `;


        // =====================================
        // THREAT INDICATORS
        // =====================================

        authenticityResult.textContent =
            prediction;


        confidenceResult.textContent =
            confidence + "%";


        fileNameResult.textContent =
            file.name;


        fileTypeResult.textContent =
            file.type || "Image";


        statusResult.textContent =
            "Completed";


        // =====================================
        // RESULT STYLE
        // =====================================

        if (
            modelPrediction === "fake" ||
            modelPrediction === "deepfake"
        ) {

            result.className =
                "result-box fake";

        }

        else {

            result.className =
                "result-box not-fake";
        }

    }


    // =====================================
    // ERROR
    // =====================================

    catch (error) {

        console.error(
            "Detection error:",
            error
        );


        result.innerHTML = `
            <h3>Detection Failed</h3>
            <p>
                Unable to complete image analysis.
            </p>
        `;


        authenticityResult.textContent =
            "Unavailable";

        confidenceResult.textContent =
            "Unavailable";

        fileNameResult.textContent =
            file.name;

        fileTypeResult.textContent =
            file.type || "Image";

        statusResult.textContent =
            "Failed";
    }
}