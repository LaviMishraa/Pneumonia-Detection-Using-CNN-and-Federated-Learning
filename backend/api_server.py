from flask import Flask, request, jsonify
import numpy as np
import cv2
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model
model = load_model("global_federated_model.h5")

def preprocess(img):
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    return np.expand_dims(img, axis=0)

@app.route("/api/predict", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({"message": "No file uploaded"}), 400

    file = request.files['file']
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"message": "Invalid image"}), 400

    img = preprocess(img)
    pred = model.predict(img)[0][0]

    result = "Pneumonia" if pred > 0.5 else "Normal"

    return jsonify({
        "prediction": result,
        "confidence": float(pred)
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)