import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pydub import AudioSegment
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------- CONFIG --------
WHITE_NOISE_FOLDER = os.environ.get("WHITE_NOISE_FOLDER", r"C:\noisedetect\data_WhiteNoise\whitenoise_train1_female")
CLEAN_AUDIO_FOLDER = os.environ.get("CLEAN_AUDIO_FOLDER", r"C:\noisedetect\data_NoWhiteNoise\nonoise1_female")

WHITE_GRAPH_DIR = os.environ.get("WHITE_GRAPH_DIR", r"C:\noisedetect\visualizewhitenoise")
CLEAN_GRAPH_DIR = os.environ.get("CLEAN_GRAPH_DIR", r"C:\noisedetect\visualizenowhitenoise")

WHITE_CSV = os.environ.get("WHITE_CSV", 'whitenoisecsv.csv')
CLEAN_CSV = os.environ.get("CLEAN_CSV", 'nowhitenoisecsv.csv')
FLATNESS_THRESHOLD = float(os.environ.get("FLATNESS_THRESHOLD", 0.25))

FFMPEG_PATH = os.environ.get("FFMPEG_PATH", r"C:\ffmpeg\bin\ffmpeg.exe")
AudioSegment.converter = FFMPEG_PATH

# -------- SETUP --------
os.makedirs(WHITE_GRAPH_DIR, exist_ok=True)
os.makedirs(CLEAN_GRAPH_DIR, exist_ok=True)

# -------- UTILITIES --------
def normalize_audio(y):
    return y / np.max(np.abs(y))

def convert_to_wav_if_needed(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.wav':
        return file_path
    audio = AudioSegment.from_file(file_path, format=ext[1:])
    wav_path = os.path.splitext(file_path)[0] + '.wav'
    audio.export(wav_path, format='wav')
    print(f"Converted {file_path} → {wav_path}")
    return wav_path

def extract_flatness_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    y = normalize_audio(y)
    flatness = librosa.feature.spectral_flatness(y=y)[0]

    mean_flat = np.mean(flatness)
    std_flat = np.std(flatness)
    ratio_high = np.sum(flatness > FLATNESS_THRESHOLD) / len(flatness)

    return flatness, mean_flat, std_flat, ratio_high, sr, len(y) / sr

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

def process_folder(folder_path, graph_dir, csv_path, label_name):
    features = []

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(('.wav', '.mp3', '.flac', '.m4a', '.ogg')):
            continue

        file_path = os.path.join(folder_path, filename)
        try:
            wav_path = convert_to_wav_if_needed(file_path)
            flatness, mean_f, std_f, ratio_high, sr, duration = extract_flatness_features(wav_path)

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

# -------- ML TRAINING + TESTING --------
def run_ml_classification(white_csv, clean_csv):
    df_white = pd.read_csv(white_csv)
    df_clean = pd.read_csv(clean_csv)

    df_white["label"] = 1  # white noise
    df_clean["label"] = 0  # clean

    df = pd.concat([df_white, df_clean], ignore_index=True)

    X = df[['mean_flatness', 'std_flatness', 'high_flatness_ratio']]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n ML Classifier Accuracy: {acc * 100:.2f}%")

    print("\n Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Clean", "White Noise"]))

    cm = confusion_matrix(y_test, y_pred)
    print("\n Confusion Matrix:\n", cm)

    # Save predictions
    result_df = X_test.copy()
    result_df["true_label"] = y_test.values
    result_df["predicted_label"] = y_pred
    result_df.to_csv("ml_classification_results.csv", index=False)
    print(" Saved classification results to ml_classification_results.csv")

# -------- MAIN RUN --------
if __name__ == "__main__":
    print(" Processing white noise folder...")
    process_folder(WHITE_NOISE_FOLDER, WHITE_GRAPH_DIR, WHITE_CSV, 'white_noise')

    print("\n Processing clean (no noise) folder...")
    process_folder(CLEAN_AUDIO_FOLDER, CLEAN_GRAPH_DIR, CLEAN_CSV, 'clean')

    print("\n Training and evaluating ML classifier...")
    run_ml_classification(WHITE_CSV, CLEAN_CSV)
