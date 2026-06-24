const features = [
    "Time",
    "V1","V2","V3","V4","V5","V6","V7","V8","V9",
    "V10","V11","V12","V13","V14","V15","V16",
    "V17","V18","V19","V20","V21","V22","V23",
    "V24","V25","V26","V27","V28",
    "Amount"
];

const container = document.getElementById("formContainer");

features.forEach(feature => {

    const label = document.createElement("label");

    label.innerText = feature;

    const input = document.createElement("input");

    input.type = "number";

    input.step = "any";

    input.id = feature;

    input.value = 0;

    container.appendChild(label);

    container.appendChild(input);

});

async function predictTransaction() {

    let payload = {};

    features.forEach(feature => {

        payload[feature] = parseFloat(
            document.getElementById(feature).value
        );

    });

    const response = await fetch(
        "http://127.0.0.1:8000/predict",
        {

            method: "POST",

            headers: {

                "Content-Type": "application/json"
            },

            body: JSON.stringify(payload)

        }
    );

    const data = await response.json();

    document.getElementById("result").innerHTML =
        `
        Prediction : ${data.prediction}
        <br><br>
        Fraud Probability : ${data.fraud_probability}
        `;
}