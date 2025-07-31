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
