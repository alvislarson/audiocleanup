import os
import numpy as np
import librosa
import soundfile as sf

def add_white_noise(speech, snr_db):
    # Generate white noise
    noise = np.random.normal(0, 1, len(speech))

    # Normalize both signals
    speech = speech / np.max(np.abs(speech))
    noise = noise / np.max(np.abs(noise))

    # Scale noise to match target SNR
    speech_power = np.mean(speech ** 2)
    noise_power = np.mean(noise ** 2)
    desired_noise_power = speech_power / (10 ** (snr_db / 10))
    noise = noise * np.sqrt(desired_noise_power / noise_power)

    # Mix noise with speech
    noisy_speech = speech + noise
    return noisy_speech

def process_folder(input_folder, output_folder, snr_db=10):
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(".wav"):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            # Load audio
            speech, sr = librosa.load(input_path, sr=None)

            # Add white noise
            noisy_speech = add_white_noise(speech, snr_db)

            # Save to output
            sf.write(output_path, noisy_speech, sr)
            print(f"Processed: {filename}")

# === USAGE ===
input_folder = r"C:\noisedetect\data_NoWhiteNoise"
output_folder = r"C:\noisedetect\data_WhiteNoise"
snr_db = 10  # adjust SNR in dB (lower = more noise)

process_folder(input_folder, output_folder, snr_db)
