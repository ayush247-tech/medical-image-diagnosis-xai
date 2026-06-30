import sys
import os
import io
import base64
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# 1. Connect the API to your ML source code
# This tells Python to look in your main project folder so it can find the 'src' directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import get_model

# 2. Initialize the Web Server
app = FastAPI(title="Medical X-Ray AI Platform")

# Allow web browsers (React) to talk to this server without security blocks
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Load the AI Model globally so it doesn't reload on every single web request
DISEASES = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule',
            'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema',
            'Fibrosis', 'Pleural_Thickening', 'Hernia']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 14
model = get_model(num_classes).to(device)

# Load the trained weights if they exist
model_path = "models/chest_xray_model.pth"
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("[✓] API loaded the trained AI model.")
else:
    print("[!] Warning: API is using the untrained base model for testing.")

model.eval()

# Initialize Grad-CAM
target_layers = [model.features[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

# Standard Image prep
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# 4. Create the API Endpoint
@app.post("/predict")
async def predict_xray(file: UploadFile = File(...)):
    # Read the uploaded image
    contents = await file.read()
    img_pil = Image.open(io.BytesIO(contents)).convert('RGB')

    # Prepare it for the model
    input_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Get the disease probabilities
    with torch.no_grad():
        outputs = model(input_tensor)
        # Convert raw math to percentages (0.0 to 1.0)
        probabilities = torch.sigmoid(outputs)[0].cpu().numpy()

    # Create a dictionary of the top 3 highest risk predictions
    results = {DISEASES[i]: round(float(probabilities[i]) * 100, 2) for i in range(num_classes)}
    top_3_predictions = dict(sorted(results.items(), key=lambda item: item[1], reverse=True)[:3])

    # Generate the Grad-CAM Heatmap
    grayscale_cam = cam(input_tensor=input_tensor)[0, :]
    img_np = np.array(img_pil.resize((224, 224))) / 255.0
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    # Convert the heatmap image into text (Base64) so it can be sent instantly over the internet
    vis_pil = Image.fromarray((visualization * 255).astype(np.uint8))
    buf = io.BytesIO()
    vis_pil.save(buf, format="PNG")
    encoded_heatmap = base64.b64encode(buf.getvalue()).decode("utf-8")

    # Return the data to the web browser
    return {
        "predictions": top_3_predictions,
        "heatmap_image": encoded_heatmap
    }