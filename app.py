from flask import Flask, request, render_template_string
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__)

# Load your model
model = load_model("tomato_disease_model_v1.h5", compile=False)

# Classes for Tomato Leaf model
classes = [
    'Bacterial Spot', 'Early Blight', 'Late Blight', 'Leaf Mold',
    'Septoria Leaf Spot', 'Spider Mites', 'Target Spot',
    'Tomato Yellow Leaf Curl Virus', 'Mosaic Virus', 'Healthy'
]

# HTML template with image preview and footer
html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Tomato Leaf Disease Detection</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(to right, #f5f7fa, #c3cfe2);
            display: flex;
            flex-direction: column;
            align-items: center;
            min-height: 100vh;
            padding-top: 50px;
            margin: 0;
        }
        h1 {
            color: #333;
            margin-bottom: 30px;
        }
        form {
            background: #ffffff;
            padding: 30px 40px;
            border-radius: 12px;
            box-shadow: 0 8px 20px rgba(0,0,0,0.2);
            text-align: center;
            margin-bottom: 20px;
        }
        input[type="file"] {
            margin: 20px 0;
        }
        button {
            background-color: #1e3a8a;
            color: white;
            padding: 12px 25px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
            transition: background 0.3s ease;
        }
        button:hover {
            background-color: #3b82f6;
        }
        .result {
            margin-top: 20px;
            font-size: 22px;
            font-weight: bold;
            color: #047857;
        }
        img {
            margin-top: 20px;
            max-width: 300px;
            border-radius: 10px;
            border: 2px solid #1e3a8a;
        }
        .footer {
            margin-top: 50px;
            color: #555;
            font-size: 14px;
        }
    </style>
</head>
<body>
    <h1>Tomato Leaf Disease Detection</h1>
    <form method="POST" enctype="multipart/form-data">
        <input type="file" name="image" accept="image/*" required><br>
        <button type="submit">Predict</button>
    </form>
    {% if image_data %}
        <img src="data:image/png;base64,{{ image_data }}" alt="Uploaded Leaf">
        <div class="result">Prediction: {{ result }}</div>
    {% endif %}
    <div class="footer">Basic prototype for Tomato Disease Prediction</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    image_data = None
    if request.method == "POST":
        img_file = request.files["image"]
        img = Image.open(img_file).resize((200, 200))  # match model input
        
        # Prepare image for model
        img_array = np.expand_dims(np.array(img)/255.0, axis=0)
        pred = np.argmax(model.predict(img_array))
        result = classes[pred]

        # Convert image to base64 to display in HTML
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        image_data = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    return render_template_string(html_template, result=result, image_data=image_data)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
