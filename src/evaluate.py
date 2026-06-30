import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

# Explainable AI Libraries
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from src.model import get_model


def run_gradcam():
    print("--- Initiating Explainable AI (Grad-CAM) ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 14

    # 1. Check if the training loop has finished saving the model
    model_path = "models/chest_xray_model.pth"
    # To run a quick test before training is done, we will just load an untrained model if necessary
    model = get_model(num_classes).to(device)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("[✓] Fully trained model loaded successfully.")
    else:
        print("[!] Warning: Trained model not found. Using untrained base model for heatmap test.")

    model.eval()  # Set model to evaluation mode

    # 2. Grab the exact test image we found earlier
    image_path = r"C:\Users\beher\PycharmProjects\medical-image-diagnosis-xai\data\nih-chest-x-ray-14-224x224-resized\images-224\images-224\00003683_001.png"

    if not os.path.exists(image_path):
        print(f"ERROR: Cannot find test image at {image_path}")
        return

    # 3. Prepare the image mathematically for the model
    img_pil = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img_pil).unsqueeze(0).to(device)

    # 4. Configure Grad-CAM to look at the deepest layer of DenseNet
    print("Generating attention heatmap...")
    target_layers = [model.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    # 5. Generate the mathematical heatmap overlay
    grayscale_cam = cam(input_tensor=input_tensor)[0, :]

    # Convert original image to a format Matplotlib can draw on
    img_np = np.array(img_pil.resize((224, 224))) / 255.0
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    # 6. Draw the side-by-side comparison
    print("[✓] Drawing results!")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    ax1.imshow(img_np)
    ax1.set_title("Original X-Ray")
    ax1.axis('off')

    ax2.imshow(visualization)
    ax2.set_title("Grad-CAM AI Heatmap")
    ax2.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_gradcam()