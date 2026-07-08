import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
from tqdm import tqdm

class ImprovedUFDClassifier(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
        self.fc1 = nn.Linear(512, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 2)
        
        # Stronger regularization
        self.dropout = nn.Dropout(0.6)
        self.batch_norm1 = nn.BatchNorm1d(1024)
        self.batch_norm2 = nn.BatchNorm1d(512)
        self.batch_norm3 = nn.BatchNorm1d(256)
        
        # Layer normalization for robustness
        self.layer_norm = nn.LayerNorm(512)
        
    def forward(self, image):
        features = self.clip.get_image_features(image)
        features = self.layer_norm(features)
        
        x = self.dropout(features)
        x = F.relu(self.batch_norm1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.batch_norm2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.batch_norm3(self.fc3(x)))
        x = self.dropout(x)
        return self.fc4(x)

class EnsembleModel(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
        
        # Three different architectures
        self.model1 = ImprovedUFDClassifier(clip_model)
        
        # Simpler architecture with different regularization
        self.model2 = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )
        
        # Deeper architecture
        self.model3 = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )
        
    def forward(self, x):
        features = self.clip.get_image_features(x)
        out1 = self.model1(x)
        out2 = self.model2(features)
        out3 = self.model3(features)
        
        # Weighted ensemble
        return out1 * 0.4 + out2 * 0.3 + out3 * 0.3

class ImprovedDeepfakeDataset(Dataset):
    def __init__(self, metadata_csv, image_dir, processor, train=True):
        print(f"Loading metadata from: {metadata_csv}")
        self.metadata = pd.read_csv(metadata_csv)
        self.image_dir = image_dir
        self.processor = processor
        self.train = train
        
        # Strong augmentation for training
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(30),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.2
            ),
            transforms.RandomPerspective(distortion_scale=0.5, p=0.5),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomAffine(
                degrees=30,
                translate=(0.2, 0.2),
                scale=(0.8, 1.2)
            ),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3)
            ], p=0.3),
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3)
        ])
        
        # Data Integrity Verification
        print("Verifying images...")
        self.valid_files = []
        self.corrupted_files = []
        
        for idx, row in tqdm(self.metadata.iterrows(), total=len(self.metadata)):
            img_name = row['Filename']
            # Skip known corrupted image
            if img_name == 'c1DVk98VHjpJOPZFOPS9NgCBrRY.jpg':
                continue
                
            img_path = os.path.join(self.image_dir, img_name)
            if os.path.exists(img_path):
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                        self.valid_files.append(idx)
                except Exception as e:
                    self.corrupted_files.append((img_name, str(e)))
            else:
                self.corrupted_files.append((img_name, "File not found"))
        
        if self.corrupted_files:
            print(f"\nFound {len(self.corrupted_files)} problematic images:")
            for f, error in self.corrupted_files[:5]:
                print(f"- {f}: {error}")
            if len(self.corrupted_files) > 5:
                print(f"... and {len(self.corrupted_files) - 5} more")
        
        print(f"\nFound {len(self.valid_files)} valid images out of {len(self.metadata)} entries")
        
        # Calculate balanced class weights
        labels = [self.metadata.iloc[idx]['Ground Truth'].lower() for idx in self.valid_files]
        fake_count = sum(1 for label in labels if label == 'fake')
        real_count = len(labels) - fake_count
        total = len(labels)
        
        self.class_weights = torch.tensor([
            total / (2 * real_count),
            total / (2 * fake_count)
        ])
        
        print(f"\nDataset Statistics:")
        print(f"Valid images: {len(self.valid_files)}")
        print(f"Real samples: {real_count}")
        print(f"Fake samples: {fake_count}")
        print(f"Class weights: {self.class_weights}")
    
    def __len__(self):
        return len(self.valid_files)
    
    def __getitem__(self, idx):
        try:
            real_idx = self.valid_files[idx]
            img_name = self.metadata.iloc[real_idx]['Filename']
            img_path = os.path.join(self.image_dir, img_name)
            
            with Image.open(img_path) as img:
                image = img.convert('RGB')
                
            if self.train:
                image = self.train_transform(image)
            
            inputs = self.processor(images=image, return_tensors="pt")
            label = 1 if self.metadata.iloc[real_idx]['Ground Truth'].lower() == 'fake' else 0
            
            return inputs['pixel_values'][0], label
            
        except Exception as e:
            print(f"Error loading image {img_name if 'img_name' in locals() else 'unknown'}: {str(e)}")
            # Return a black image as fallback
            dummy_image = torch.zeros((3, 224, 224))
            label = 1 if self.metadata.iloc[real_idx]['Ground Truth'].lower() == 'fake' else 0
            return dummy_image, label
