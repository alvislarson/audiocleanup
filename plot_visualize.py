import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pydub import AudioSegment

# -------- PATHS --------
WHITE_NOISE_FOLDER = os.environ.get("WHITE_NOISE_FOLDER", os.path.join(os.getcwd(), "data_WhiteNoise", "whitenoise_train1_female"))
CLEAN_AUDIO_FOLDER = os.environ.get("CLEAN_AUDIO_FOLDER", os.path.join(os.getcwd(), "data_NoWhiteNoise", "nonoise1_female"))

WHITE_GRAPH_DIR = os.environ.get("WHITE_GRAPH_DIR", os.path.join(os.getcwd(), "visualizewhitenoise"))
CLEAN_GRAPH_DIR = os.environ.get("CLEAN_GRAPH_DIR", os.path.join(os.getcwd(), "visualizenowhitenoise"))

WHITE_CSV = os.environ.get("WHITE_CSV", os.path.join(os.getcwd(), "whitenoisecsv.csv"))
CLEAN_CSV = os.environ.get("CLEAN_CSV", os.path.join(os.getcwd(), "nowhitenoisecsv.csv"))

FLATNESS_THRESHOLD = float(os.environ.get("FLATNESS_THRESHOLD", "0.25"))

# Optional: If ffmpeg isn’t in your system path, explicitly set it here
AudioSegment.converter = os.environ.get(
    "FFMPEG_PATH",
    os.path.join(os.getcwd(), "ffmpeg", "bin", "ffmpeg.exe")
)

os.makedirs(WHITE_GRAPH_DIR, exist_ok=True)
os.makedirs(CLEAN_GRAPH_DIR, exist_ok=True)

# -------- Audio Normalization --------
def normalize_audio(y):
    return y / np.max(np.abs(y))

# -------- Format Conversion --------
def convert_to_wav_if_needed(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.wav':
        return file_path  # Already in correct format

    audio = AudioSegment.from_file(file_path, format=ext[1:])
    wav_path = os.path.splitext(file_path)[0] + '.wav'
    audio.export(wav_path, format='wav')
    print(f"Converted {file_path} → {wav_path}")
    return wav_path

# -------- Convert All Files in Folder to WAV --------
def batch_convert_to_wav(folder):
    for filename in os.listdir(folder):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ['.wav', '.mp3', '.flac', '.m4a', '.ogg']:
            continue
        file_path = os.path.join(folder, filename)
        try:
            convert_to_wav_if_needed(file_path)
        except Exception as e:
            print(f"Error converting {filename}: {e}")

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
        if not filename.lower().endswith('.wav'):
            continue

        file_path = os.path.join(folder_path, filename)
        try:
            flatness, mean_f, std_f, ratio_high, sr, duration = extract_flatness_features(file_path)

            title = f"{filename} | μ={mean_f:.3f}, σ={std_f:.3f}, ratio={ratio_high:.2f}"
            graph_path = os.path.join(graph_dir, os.path.splitext(filename)[0] + "_flatness.png")
            save_flatness_plot(flatness, sr, duration, graph_path, title)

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

    df = pd.DataFrame(features)
    df.to_csv(csv_path, index=False)
    print(f"Saved feature data to {csv_path}")

# -------- MAIN RUN --------
print("Converting files to .wav...")
batch_convert_to_wav(WHITE_NOISE_FOLDER)
batch_convert_to_wav(CLEAN_AUDIO_FOLDER)

print("\nProcessing white noise folder...")
process_folder(WHITE_NOISE_FOLDER, WHITE_GRAPH_DIR, WHITE_CSV, 'white_noise')

print("\nProcessing clean (no noise) folder...")
process_folder(CLEAN_AUDIO_FOLDER, CLEAN_GRAPH_DIR, CLEAN_CSV, 'clean')
