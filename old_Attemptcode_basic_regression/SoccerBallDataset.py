import os
import torch
from PIL import Image
import pandas as pd
from torchvision import transforms
from torch.utils.data import Dataset


class SoccerBallDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir

        # Load annotations
        annotation_file_path = os.path.join(data_dir, '_annotations.csv')
        self.annotations = pd.read_csv(annotation_file_path)

        # Keep only rows with 'ball' in class
        self.annotations = self.annotations[
            self.annotations['class'].str.contains('ball', case=False)
        ]

        # Unique image filenames
        self.image_filename = self.annotations['filename'].unique()
        print(f'Loaded {len(self.image_filename)} images from {data_dir}')

        # Transform (normalize only, no resizing)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.image_filename)

    def __getitem__(self, index):
        image_filename = self.image_filename[index]
        image_path = os.path.join(self.data_dir, image_filename)

        # Load original image (no resize)
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image)

        # Get bounding box
        bounding_box_data = self.annotations[self.annotations['filename'] == image_filename].iloc[0]

        # Normalize bbox coordinates to 0-1 based on original image size
        xmin = bounding_box_data['xmin'] / 1920
        ymin = bounding_box_data['ymin'] / 1080
        xmax = bounding_box_data['xmax'] / 1920
        ymax = bounding_box_data['ymax'] / 1080

        target = torch.tensor([xmin, ymin, xmax, ymax], dtype=torch.float32)

        return image_tensor, target
