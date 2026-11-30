
/* =========================================
   1. CSV LOADING AND PARSING
========================================= */

async function loadCSV(filename) {

    const response = await fetch(filename);

    if (!response.ok) {
        throw new Error("Unable to load " + filename);
    }

    const csvText = await response.text();

    return parseCSV(csvText);
}


function parseCSV(text) {

    const rows = [];
    let row = [];
    let value = "";
    let insideQuotes = false;

    for (let i = 0; i < text.length; i++) {

        const char = text[i];
        const next = text[i + 1];

        if (char === '"' && insideQuotes && next === '"') {
            value += '"';
            i++;
        }
        else if (char === '"') {
            insideQuotes = !insideQuotes;
        }
        else if (char === "," && !insideQuotes) {
            row.push(value);
            value = "";
        }
        else if ((char === "\n" || char === "\r") && !insideQuotes) {

            if (char === "\r" && next === "\n") {
                i++;
            }

            row.push(value);

            if (row.some(item => item.trim() !== "")) {
                rows.push(row);
            }

            row = [];
            value = "";
        }
        else {
            value += char;
        }
    }

    row.push(value);

    if (row.some(item => item.trim() !== "")) {
        rows.push(row);
    }

    if (rows.length === 0) {
        return [];
    }

    const headers = rows[0].map(header => header.trim());

    return rows.slice(1).map(record => {

        const object = {};

        headers.forEach((header, index) => {
            object[header] = (record[index] || "").trim();
        });

        return object;
    });
}


/* =========================================
   2. GLOBAL DATA
========================================= */

let predictionRecords = [];
let performanceChart = null;


/* =========================================
   3. DASHBOARD INITIALIZATION
========================================= */

async function initializeDashboard() {

    try {

        // UPDATED CSV PATH
        const comparisonData = await loadCSV("model_comparison.csv");

        // UPDATED CSV PATH
        predictionRecords = await loadCSV(
            "email_spam_test_predictions.csv"
        );

        displaySummary(predictionRecords, comparisonData);

        displayComparison(comparisonData);

        displayPredictions(predictionRecords);

        createPerformanceChart(comparisonData);

    }
    catch (error) {

        console.error("Dashboard loading error:", error);

        const table = document.getElementById("predictionTable");

        if (table) {
            table.textContent = "Unable to load dashboard data.";
        }
    }
}


/* =========================================
   4. SUMMARY CARDS
========================================= */

function displaySummary(records, comparisonData) {

    const total = records.length;

    const spam = records.filter(record =>
        String(record.Actual_Category).toLowerCase() === "spam"
    ).length;

    const ham = records.filter(record =>
        String(record.Actual_Category).toLowerCase() === "ham"
    ).length;

    const accuracies = comparisonData.map(record =>
        parseFloat(record.Accuracy)
    ).filter(Number.isFinite);

    const bestAccuracy = accuracies.length
        ? Math.max(...accuracies)
        : 0;

    document.getElementById("totalEmails").textContent = total;

    document.getElementById("spamEmails").textContent = spam;

    document.getElementById("hamEmails").textContent = ham;

    document.getElementById("bestAccuracy").textContent =
        bestAccuracy.toFixed(2) + "%";
}


/* =========================================
   5. MODEL COMPARISON TABLE
========================================= */

function displayComparison(data) {

    const table = document.getElementById("comparisonTable");

    table.replaceChildren();

    data.forEach(record => {

        const row = document.createElement("tr");

        const model = record.Model || record.Algorithm || "";

        const values = [
            model,
            record.Accuracy,
            record.Precision,
            record.Recall,
            record.F1_Score || record.F1
        ];

        values.forEach((value, index) => {

            const cell = document.createElement("td");

            cell.textContent = index === 0
                ? value || "-"
                : formatMetric(value);

            row.appendChild(cell);
        });

        table.appendChild(row);
    });
}


function formatMetric(value) {

    const number = parseFloat(value);

    if (!Number.isFinite(number)) {
        return value || "-";
    }

    return number.toFixed(2) + "%";
}


/* =========================================
   6. HISTORICAL PREDICTION TABLE
========================================= */

function displayPredictions(records) {

    const table = document.getElementById("predictionTable");

    table.replaceChildren();

    const searchValue = document.getElementById("searchEmail")
        .value.toLowerCase();

    const category = document.getElementById("filterCategory").value;

    const filteredRecords = records.filter(record => {

        const email = String(
            record.email_text || record.Email || record.email || ""
        );

        const actual = String(record.Actual_Category || "");

        const matchesSearch = email.toLowerCase().includes(searchValue);

        const matchesCategory =
            category === "All" ||
            actual.toLowerCase() === category.toLowerCase();

        return matchesSearch && matchesCategory;
    });

    filteredRecords.forEach(record => {

        const row = document.createElement("tr");

        const values = [
            record.email_text || record.Email || record.email || "",
            record.Actual_Category || "",
            record.Kalman_Filter_Prediction ?? "",
            record.HMM_Prediction ?? "",
            record.DBN_Prediction ?? ""
        ];

        values.forEach((value, index) => {

            const cell = document.createElement("td");

            // Convert numeric predictions into readable categories
            if (index >= 2) {
                const prediction = String(value).trim();

                if (prediction === "1") {
                    value = "Spam";
                }
                else if (prediction === "0") {
                    value = "Ham";
                }
            }

            cell.textContent = value;

            if (index > 0) {

                const categoryValue = String(value).toLowerCase();

                if (categoryValue === "spam") {
                    cell.classList.add("spam");
                }
                else if (
                    categoryValue === "ham" ||
                    categoryValue === "not spam"
                ) {
                    cell.classList.add("ham");
                }
            }

            row.appendChild(cell);
        });

        table.appendChild(row);
    });

    document.getElementById("recordCount").textContent =
        "Showing " + filteredRecords.length + " records";
}


/* =========================================
   7. SEARCH AND FILTER
========================================= */

document.getElementById("searchEmail").addEventListener(
    "input",
    () => displayPredictions(predictionRecords)
);

document.getElementById("filterCategory").addEventListener(
    "change",
    () => displayPredictions(predictionRecords)
);


/* =========================================
   8. PERFORMANCE CHART
========================================= */

function createPerformanceChart(comparison) {

    const canvas = document.getElementById("performanceChart");

    if (!canvas) {
        console.error("Performance chart canvas not found!");
        return;
    }

    if (window.performanceChartInstance) {
        window.performanceChartInstance.destroy();
    }

    const algorithms = comparison.map(row => row.Algorithm);

    const accuracy = comparison.map(row => Number(row.Accuracy) * 100);
    const precision = comparison.map(row => Number(row.Precision) * 100);
    const recall = comparison.map(row => Number(row.Recall) * 100);
    const f1Score = comparison.map(row => Number(row.F1_Score) * 100);

    window.performanceChartInstance = new Chart(canvas, {
        type: "bar",

        data: {
            labels: algorithms,

            datasets: [
                {
                    label: "Accuracy",
                    data: accuracy
                },
                {
                    label: "Precision",
                    data: precision
                },
                {
                    label: "Recall",
                    data: recall
                },
                {
                    label: "F1 Score",
                    data: f1Score
                }
            ]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: {
                        display: true,
                        text: "Performance (%)"
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: "Algorithms"
                    }
                }
            },

            plugins: {
                legend: {
                    display: true,
                    position: "top"
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return context.dataset.label + ": " +
                                context.parsed.y.toFixed(2) + "%";
                        }
                    }
                }
            }
        }
    });
}


/* =========================================
   9. LIVE EMAIL PREDICTION
========================================= */

document.getElementById("predictionForm").addEventListener(
    "submit",
    async function(event) {

        event.preventDefault();

        const email = document.getElementById("emailInput").value.trim();

        const button = document.getElementById("predictButton");

        const status = document.getElementById("predictionStatus");

        const results = document.getElementById("livePredictionResults");

        const table = document.getElementById("livePredictionTable");

        const details = document.getElementById("kalmanDetails");

        if (!email) {

            status.textContent = "Please enter an email message.";

            results.hidden = true;

            return;
        }

        button.disabled = true;

        button.textContent = "Predicting...";

        status.textContent = "Analyzing email using trained models...";

        results.hidden = true;

        table.replaceChildren();

        details.textContent = "";

        try {

            const response = await fetch(
                "http://127.0.0.1:5000/predict",
                {
                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify({
                        email: email
                    })
                }
            );

            const data = await response.json();

            if (!response.ok || data.status !== "success") {
                throw new Error(data.error || "Prediction failed.");
            }

            const predictions = [
                {
                    name: "Kalman Filter",
                    result: data.predictions.Kalman_Filter.prediction
                },
                {
                    name: "Hidden Markov Model",
                    result: data.predictions.HMM.prediction
                },
                {
                    name: "Dynamic Bayesian Network",
                    result: data.predictions.DBN.prediction
                }
            ];

            predictions.forEach(model => {

                const row = document.createElement("tr");

                const modelCell = document.createElement("td");

                modelCell.textContent = model.name;

                const resultCell = document.createElement("td");

                resultCell.textContent = model.result;

                resultCell.classList.add(
                    String(model.result).toLowerCase() === "spam"
                        ? "spam"
                        : "ham"
                );

                row.appendChild(modelCell);

                row.appendChild(resultCell);

                table.appendChild(row);
            });

            const kalman = data.predictions.Kalman_Filter;

            if (
                typeof kalman.score === "number" &&
                typeof kalman.threshold === "number"
            ) {
                details.textContent =
                    "Kalman Filter Score: " + kalman.score +
                    " | Threshold: " + kalman.threshold;
            }

            results.hidden = false;

            status.textContent = "Prediction completed successfully.";

        }
        catch (error) {

            console.error("Prediction error:", error);

            status.textContent =
                "Unable to connect to the Flask backend. Make sure app.py is running.";

        }
        finally {

            button.disabled = false;

            button.textContent = "Predict Email";
        }
    }
);


/* =========================================
   10. START DASHBOARD
========================================= */

initializeDashboard();
