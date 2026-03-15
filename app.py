from flask import Flask, render_template, request
from transformers import pipeline
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Deepfake Image Model
processor = AutoImageProcessor.from_pretrained(
    "PRITHIVSAKTHIUR/deepfake-detector-model-v1"
)

model = AutoModelForImageClassification.from_pretrained(
    "PRITHIVSAKTHIUR/deepfake-detector-model-v1"
)

# Fake News Text Model
text_detector = pipeline(
    "text-classification",
    model="mrm8488/bert-tiny-finetuned-fake-news-detection"
)

@app.route("/")
def home():
    return render_template("index.html")


# IMAGE DETECTION
@app.route("/detect-image", methods=["POST"])
def detect_image():

    image_result = None
    image_name = None
    confidence = None

    file = request.files.get("image")

    if file and file.filename != "":

        image_name = file.filename

        path = os.path.join(UPLOAD_FOLDER, image_name)

        file.save(path)

        img = Image.open(path).convert("RGB")

        inputs = processor(images=img, return_tensors="pt")

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)

        pred = torch.argmax(probs).item()

        confidence = round(probs[0][pred].item()*100,2)

        labels = model.config.id2label

        image_result = labels[pred]

    return render_template(
        "index.html",
        image_result=image_result,
        image=image_name,
        confidence=confidence
    )


# TEXT DETECTION
@app.route("/detect-text", methods=["POST"])
def detect_text():

    text_result = None

    text = request.form.get("news")

    if text and text.strip() != "":

        result = text_detector(text)[0]

        text_result = "FAKE" if result["label"] == "LABEL_1" else "REAL"

    return render_template(
        "index.html",
        text_result=text_result
    )


if __name__ == "__main__":
    app.run(debug=True)
