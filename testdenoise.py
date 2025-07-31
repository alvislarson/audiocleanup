import torch
import torchaudio
from speechbrain.pretrained import SpectralMaskEnhancement

# Load pretrained model
enhancer = SpectralMaskEnhancement.from_hparams(
    source="speechbrain/mtl-mimic-voicebank",
    savedir="pretrained_models/speech_enhancement"
)

def denoise_with_speechbrain(input_path, output_path):
    # Load noisy audio
    noisy_waveform, sr = torchaudio.load(input_path)

    # Enhance/denoise
    enhanced_waveform = enhancer.enhance(noisy_waveform, lengths=torch.tensor([1.0]))

    # Save output
    torchaudio.save(output_path, enhanced_waveform.squeeze(0), sample_rate=sr)
    print(f"Denoised saved: {output_path}")

# === Example ===
input_wav = "white_noised_wav_folder/sample.wav"
output_wav = "denoised_output/sample_denoised.wav"
denoise_with_speechbrain(input_wav, output_wav)




#pip install speechbrain
#pip install torchaudio

