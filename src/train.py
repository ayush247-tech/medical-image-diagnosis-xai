import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.model import get_model
from src.dataset import ChestXrayDataset


def train_model():
    # 1. Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 14
    batch_size = 16  # Processes 16 images at a time
    learning_rate = 0.001
    epochs = 3  # Number of times to loop through the entire dataset

    print(f"--- Starting Training on {device} ---")

    # 2. Update these paths if your files are named differently inside the data folder
    # 2. Dynamically find the project root directory
    current_dir = os.path.dirname(os.path.abspath(__file__))  # This gets the 'src' folder
    project_root = os.path.dirname(current_dir)  # This goes up one level to your main project folder

    # 2. Hardcoded Absolute Paths
    csv_path = r"C:\Users\beher\PycharmProjects\medical-image-diagnosis-xai\data\nih-chest-x-ray-14-224x224-resized\Data_Entry_2017.csv"

    # Assuming your pictures are in an 'images' folder right next to the CSV
    # We changed \images to \images-224 at the end of this line# The final, flawless absolute path
    image_dir = r"C:\Users\beher\PycharmProjects\medical-image-diagnosis-xai\data\nih-chest-x-ray-14-224x224-resized\images-224\images-224"
    print(f"Checking CSV exactly at: {csv_path}")
    print(f"Checking Images exactly at: {image_dir}")
    # Check if files exist before starting
    if not os.path.exists(csv_path):
        print(f"ERROR: Cannot find CSV at {csv_path}. Please check your folder structure.")
        return

    # 3. Load Data
    dataset = ChestXrayDataset(csv_file=csv_path, image_dir=image_dir)
    # DataLoader handles shuffling the data and feeding it in batches
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 4. Initialize Model, Loss, and Optimizer
    model = get_model(num_classes).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 5. The Training Loop
    for epoch in range(epochs):
        model.train()  # Set model to training mode
        running_loss = 0.0

        for batch_idx, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)

            # Step A: Clear old gradients
            optimizer.zero_grad()

            # Step B: Forward Pass (Make a prediction)
            outputs = model(images)

            # Step C: Calculate the Error (Loss)
            loss = criterion(outputs, labels)

            # Step D: Backward Pass (Learn from the error)
            loss.backward()

            # Step E: Update the Weights
            optimizer.step()

            running_loss += loss.item()

            # Print progress every 10 batches
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}] | Batch [{batch_idx}/{len(dataloader)}] | Loss: {loss.item():.4f}")

        print(f"--- End of Epoch {epoch + 1} | Average Loss: {running_loss / len(dataloader):.4f} ---")

    # 6. Save the trained model
    torch.save(model.state_dict(), "models/chest_xray_model.pth")
    print("\n[✓] Training Complete! Model saved to 'models/chest_xray_model.pth'")


if __name__ == "__main__":
    train_model()