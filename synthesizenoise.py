import os
import numpy as np
import librosa
import soundfile as sf
from pydub import AudioSegment
import traceback

# Recommendation: Add FFmpeg's 'bin' folder to your system's PATH environment variable.
# If you do that, you can remove the following line.
# If you must keep it, double-check that this path is 100% correct.
# AudioSegment.converter = r"PATH_TO_FFMPEG_EXECUTABLE"


def add_white_noise(speech, snr_db):
    """
    Adds white noise to a signal at a specified Signal-to-Noise Ratio (SNR).
    
    Args:
        speech (np.array): The input audio signal (as a NumPy array).
        snr_db (float): The desired SNR in decibels.
        
    Returns:
        np.array: The noisy audio signal.
    """
    # Calculate power of the original speech signal
    speech_power = np.mean(speech ** 2)
    
    # Calculate the required noise power for the desired SNR
    # P_noise = P_speech / (10^(SNR/10))
    noise_power = speech_power / (10 ** (snr_db / 10))
    
    # Generate white noise with the calculated power (variance)
    # np.random.normal(mean, standard_deviation, size)
    # variance = standard_deviation^2
    noise = np.random.normal(0, np.sqrt(noise_power), len(speech))
    
    return speech + noise

def process_folder(input_folder, output_folder, snr_db=10):
    """
    Processes all .flac and .wav files in a folder: converts them to .wav (if needed),
    adds white noise, and saves them to an output folder.
    """
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):
        if not (filename.lower().endswith(".flac") or filename.lower().endswith(".wav")):
            continue # Skip non-audio files

        # Use a try-except block to handle potential errors with a single file
        # and allow the script to continue with the next one.
        try:
            base_name = os.path.splitext(filename)[0]
            input_path = os.path.join(input_folder, filename)
            # We'll create a temporary WAV file in the output folder to avoid cluttering the input
            temp_wav_path = os.path.join(output_folder, base_name + "_temp.wav")

            # --- Step 1: Convert FLAC to WAV (if necessary) ---
            if filename.lower().endswith(".flac"):
                sound = AudioSegment.from_file(input_path, format="flac")
                sound.export(temp_wav_path, format="wav")
                path_to_load = temp_wav_path
                print(f"Converted: {filename} → {os.path.basename(temp_wav_path)}")
            else:
                # If it's already a .wav, just use its original path
                path_to_load = input_path

            # --- Step 2: Load audio with Librosa ---
            # librosa loads audio as float, normalized between -1.0 and 1.0
            speech, sr = librosa.load(path_to_load, sr=None)

            # --- Step 3: Add noise ---
            noisy_speech = add_white_noise(speech, snr_db)
            
            # --- Step 4: Normalize the FINAL signal to prevent clipping ---
            max_val = np.max(np.abs(noisy_speech))
            if max_val > 1.0:
                noisy_speech = noisy_speech / max_val
            
            # --- Step 5: Save the final noisy audio ---
            output_path = os.path.join(output_folder, base_name + "_noisy.wav")
            sf.write(output_path, noisy_speech, sr)
            print(f"Processed and saved: {filename} → {os.path.basename(output_path)}")

            # --- Step 6: Clean up temporary file ---
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)

        except Exception as e:
            print(f"Failed to process {filename}. Error: {e}")
            traceback.print_exc() # Prints detailed error information


# === USAGE ===
# Use environment variables for folder paths, with defaults if not set
input_folder = os.environ.get("NOISEDETECT_INPUT_FOLDER", r"C:\noisedetect\data_NoWhiteNoise")
output_folder = os.environ.get("NOISEDETECT_OUTPUT_FOLDER", r"C:\noisedetect\data_WhiteNoise")
snr_db = int(os.environ.get("NOISEDETECT_SNR_DB", "10"))  # Lower value means more noise

process_folder(input_folder, output_folder, snr_db)