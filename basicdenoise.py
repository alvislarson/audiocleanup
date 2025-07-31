import noisereduce as nr
import librosa
import soundfile as sf

def denoise_audio(input_path, output_path, noise_start=0.0, noise_end=0.5):
    # Load audio
    y, sr = librosa.load(input_path, sr=None)

    # Estimate noise from a silent/noise-only section
    start_sample = int(noise_start * sr)
    end_sample = int(noise_end * sr)
    noise_clip = y[start_sample:end_sample]

    # Apply noise reduction
    denoised = nr.reduce_noise(y=y, sr=sr, y_noise=noise_clip)

    # Save output
    sf.write(output_path, denoised, sr)
    print(f"Denoised saved to: {output_path}")

# === USAGE ===
input_wav = "white_noised_wav_folder/sample.wav"
output_wav = "denoised_output/sample_denoised.wav"
denoise_audio(input_wav, output_wav, noise_start=0.0, noise_end=0.5)
