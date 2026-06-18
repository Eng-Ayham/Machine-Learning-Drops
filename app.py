from flask import Flask, render_template, request
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import os


app = Flask(__name__)


# =========================
# Upload folder
# =========================

UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


# =========================
# Classes
# عدلها حسب ترتيبك في التدريب
# =========================

class_names = [
    "Baby   (1-4)",
    "Child  (5-12)",
    "Teen   (13-19)",
    "Adult  (20-35)",
    "Middle-Age  (36-59)",
    "Senior  (+60)"
]


# =========================
# Image Transform
# نفس Transform التدريب
# =========================

transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[0.485,0.456,0.406],

        std=[0.229,0.224,0.225]

    )
])


# =========================
# Create Model
# =========================

DeepModel = models.mobilenet_v2(
    weights=None
)


# آخر طبقة بعدد الكلاسات
DeepModel.classifier[1] = nn.Linear(
    1280,
    6
)


# =========================
# Load trained weights
# =========================

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "AgeModel.pth"
)


DeepModel.load_state_dict(

    torch.load(
        MODEL_PATH,
        map_location=torch.device("cpu")
    )

)


DeepModel.eval()


print("Model loaded successfully!")



# =========================
# Prediction function
# =========================

def predict_image(path):

    image = Image.open(path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)


    with torch.no_grad():

        output = DeepModel(image)

        probabilities = torch.softmax(
            output,
            dim=1
        )


        confidence, prediction = torch.max(
            probabilities,
            1
        )


    index = prediction.item()


    predicted_class = class_names[index]


    scores = {}

    for i, cls in enumerate(class_names):

        scores[cls] = round(
            probabilities[0][i].item()*100,
            2
        )


    return (
        predicted_class,
        round(confidence.item()*100,2),
        scores
    )


# =========================
# Main page
# =========================

@app.route("/", methods=["GET","POST"])

def home():

    prediction = None

    confidence = None

    image_path = None

    scores = None



    if request.method == "POST":


        file = request.files["image"]


        if file:


            image_path = os.path.join(

                UPLOAD_FOLDER,

                file.filename

            )


            file.save(image_path)



            prediction, confidence, scores = predict_image(image_path)



    return render_template(
    "index.html",
    prediction=prediction,
    confidence=confidence,
    image_path=image_path,
    classes=class_names,
    scores=scores
)



# =========================
# Run Server
# =========================

if __name__ == "__main__":


    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True

    )