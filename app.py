from flask import Flask, render_template, request
import os
print("RUNNING FROM:", os.getcwd())
print("APP FILE:", __file__)


import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

model = load_model("model.h5")

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Explicit mapping (NO UNKNOWN STRING USED)
INDEX_TO_LABEL = {
    0: "NON_RECYCLABLE",
    1: "ORGANIC",
    2: "RECYCLABLE"
}


@app.route("/")
def home():
    return render_template("upload.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    img = image.load_img(file_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0]
    index = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100

    # 🚨 ABSOLUTE BLOCK
    if index == 3:
        result_text = "Please upload a valid waste image"
        image_to_show = None
    else:
        result_text = f"{INDEX_TO_LABEL[index]} ({confidence:.2f}%)"
        image_to_show = file.filename

    return render_template(
        "result.html",
        result_text=result_text,
        image=image_to_show
    )


if __name__ == "__main__":
    app.run(debug=True)

