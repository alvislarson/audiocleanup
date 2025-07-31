import os

# Define updated folder-structured DAE trainer using spectral flatness
dae_flatness_code = {
    "dae_trainer/__init__.py": "",
    "dae_trainer/config.py": """
import os

# Configuration settings
SAMPLE_RATE = 16000
BATCH_SIZE = 16
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
TRAIN_DATA_DIR = "data/train"
VAL_DATA_DIR = "data/val"
MODEL_DIR = "models"
DEVICE = "cuda"  # or "cpu"
""",
    "dae_trainer/model.py": """
import torch.nn as nn

class DenoisingAutoencoder(nn.Module):
    def __init__(self, input_dim=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        return self.decoder(encoded)
""",
    "dae_trainer/dataset.py": """
import os
import torch
import librosa
import numpy as np
from torch.utils.data import Dataset

def extract_flatness_features(audio, sr):
    S = librosa.stft(audio)
    flatness = librosa.feature.spectral_flatness(S=np.abs(S))[0]
    return np.array([
        np.mean(flatness),
        np.std(flatness),
        np.max(flatness) / (np.mean(flatness) + 1e-6)
    ], dtype=np.float32)

class SpectralFlatnessDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, sr=16000):
        self.noisy_paths = sorted([os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir) if f.endswith(".wav")])
        self.clean_paths = sorted([os.path.join(clean_dir, f) for f in os.listdir(clean_dir) if f.endswith(".wav")])
        self.sr = sr

    def __len__(self):
        return len(self.noisy_paths)

    def __getitem__(self, idx):
        noisy, _ = librosa.load(self.noisy_paths[idx], sr=self.sr)
        clean, _ = librosa.load(self.clean_paths[idx], sr=self.sr)
        noisy_feat = extract_flatness_features(noisy, self.sr)
        clean_feat = extract_flatness_features(clean, self.sr)
        return torch.tensor(noisy_feat), torch.tensor(clean_feat)
""",
    "dae_trainer/train.py": """
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dae_trainer.model import DenoisingAutoencoder
from dae_trainer.dataset import SpectralFlatnessDataset
from dae_trainer.config import *

def train():
    model = DenoisingAutoencoder(input_dim=3).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    train_data = SpectralFlatnessDataset(os.path.join(TRAIN_DATA_DIR, "noisy"),
                                         os.path.join(TRAIN_DATA_DIR, "clean"))
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        for noisy_feat, clean_feat in train_loader:
            noisy_feat = noisy_feat.to(DEVICE)
            clean_feat = clean_feat.to(DEVICE)
            output = model(noisy_feat)
            loss = criterion(output, clean_feat)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {total_loss/len(train_loader):.4f}")
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "dae_flatness_model.pth"))
    print("Model saved.")

if __name__ == "__main__":
    train()
"""
}

# Write files and zip it
zip_path = "/mnt/data/dae_flatness_trainer.zip"
import zipfile
with zipfile.ZipFile(zip_path, "w") as zipf:
    for file_path, content in dae_flatness_code.items():
        temp_path = f"/tmp/{file_path}"
        os.makedirs(os.path.dirname(temp_path), exist_ok=True)
        with open(temp_path, "w") as f:
            f.write(content)
        zipf.write(temp_path, arcname=file_path)

zip_path
