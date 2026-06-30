import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

# The 14 official diseases tracked in the NIH dataset
DISEASES = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule',
            'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema',
            'Fibrosis', 'Pleural_Thickening', 'Hernia']


class ChestXrayDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.data_frame = pd.read_csv(csv_file)
        self.image_dir = image_dir

        # If no transform is provided, we format the image exactly how DenseNet expects it
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                # Standard ImageNet normalization values
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # 1. Get the image file name
        img_name = os.path.join(self.image_dir, self.data_frame.iloc[idx, 0])

        # 2. Open the image and apply PyTorch transforms (converts to Tensor)
        image = Image.open(img_name).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # 3. Get the raw text label from the CSV (e.g., "Atelectasis|Effusion")
        label_text = str(self.data_frame.iloc[idx, 1])

        # 4. Create a blank list of 14 zeros
        label_tensor = torch.zeros(len(DISEASES))

        # 5. Flip the 0 to a 1 for every disease the patient has
        if label_text != 'No Finding':
            patient_diseases = label_text.split('|')
            for disease in patient_diseases:
                if disease in DISEASES:
                    disease_index = DISEASES.index(disease)
                    label_tensor[disease_index] = 1.0

        return image, label_tensor


if __name__ == "__main__":
    print("[✓] Dataset script upgraded to support mathematical multi-label encoding.")