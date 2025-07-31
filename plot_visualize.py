import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


WHITE_NOISE_FOLDER = 'path/to/white_noise_wavs'
CLEAN_AUDIO_FOLDER = 'path/to/clean_wavs'

WHITE_GRAPH_DIR = "C:\noisedetect\visualizewhitenoise"
CLEAN_GRAPH_DIR = 'nowhitenoisegraph'

WHITE_CSV = 'whitenoisecsv.csv'
CLEAN_CSV = 'nowhitenoisecsv.csv'

FLATNESS_THRESHOLD = 0.25  # for frame-wise flatness

# -------- SETUP --------
os.makedirs(WHITE_GRAPH_DIR, exist_ok=True)
os.makedirs(CLEAN_GRAPH_DIR, exist_ok=True)

# -------- Audio Normalization --------
def normalize_audio(y):
    return y / np.max(np.abs(y))

# -------- Feature Extraction --------
def extract_flatness_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    y = normalize_audio(y)
    flatness = librosa.feature.spectral_flatness(y=y)[0]

    mean_flat = np.mean(flatness)
    std_flat = np.std(flatness)
    ratio_high = np.sum(flatness > FLATNESS_THRESHOLD) / len(flatness)

    return flatness, mean_flat, std_flat, ratio_high, sr, len(y) / sr

# -------- Plot Graph --------
def save_flatness_plot(flatness, sr, duration, out_path, title):
    frames = np.arange(len(flatness))
    t = librosa.frames_to_time(frames, sr=sr)

    plt.figure(figsize=(10, 4))
    plt.plot(t, flatness, color='magenta', label='Spectral Flatness')
    plt.title(title)
    plt.xlabel('Time (s)')
    plt.ylabel('Flatness')
    plt.ylim([0, 0.55])
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# -------- Process Folder --------
def process_folder(folder_path, graph_dir, csv_path, label_name):
    features = []

    for filename in os.listdir(folder_path):
        if filename.endswith('.wav'):
            filepath = os.path.join(folder_path, filename)
            try:
                flatness, mean_f, std_f, ratio_high, sr, duration = extract_flatness_features(filepath)

                # Save graph
                title = f"{filename} | μ={mean_f:.3f}, σ={std_f:.3f}, ratio={ratio_high:.2f}"
                graph_path = os.path.join(graph_dir, os.path.splitext(filename)[0] + "_flatness.png")
                save_flatness_plot(flatness, sr, duration, graph_path, title)

                # Save feature data
                features.append({
                    'filename': filename,
                    'mean_flatness': mean_f,
                    'std_flatness': std_f,
                    'high_flatness_ratio': ratio_high,
                    'label': label_name
                })

                print(f"Processed: {filename}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    # Save to CSV
    df = pd.DataFrame(features)
    df.to_csv(csv_path, index=False)
    print(f"\nSaved feature data to {csv_path}")

# -------- MAIN RUN --------
print("Processing white noise folder...")
process_folder(WHITE_NOISE_FOLDER, WHITE_GRAPH_DIR, WHITE_CSV, 'white_noise')

print("\nProcessing clean (no noise) folder...")
process_folder(CLEAN_AUDIO_FOLDER, CLEAN_GRAPH_DIR, CLEAN_CSV, 'clean')