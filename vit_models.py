import torch
import torch.nn as nn
import torch.nn.functional as F


class ImprovedViTClassifier(nn.Module):
    def __init__(self, vit_model):
        super().__init__()
        self.vit = vit_model

        # ViT-base hidden size is 768; CLIP was 512
        self.fc1 = nn.Linear(768, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 2)

        # Stronger regularization (same as CLIP head)
        self.dropout = nn.Dropout(0.6)
        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)

        # Layer normalization for robustness
        self.layer_norm = nn.LayerNorm(768)

    def forward(self, pixel_values):
        outputs = self.vit(pixel_values=pixel_values)
        # Use the CLS token. .contiguous() is needed because slicing
        # produces a non-contiguous view that breaks on MPS in training.
        features = outputs.last_hidden_state[:, 0, :].contiguous()
        features = self.layer_norm(features)

        x = self.dropout(features)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        return self.fc4(x)
