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

        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {total_loss / len(train_loader):.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "dae_flatness_model.pth"))
    print("Model saved.")

if __name__ == "__main__":
    train()
