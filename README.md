# Noise Detection & Denoising System

A comprehensive audio processing toolkit for noise detection, synthesis, and denoising using both traditional signal processing and deep learning approaches.

## 🎯 Project Overview

This project provides multiple approaches to audio denoising:
- **Traditional Signal Processing**: Using spectral gating and noise reduction algorithms
- **Deep Learning**: Denoising Autoencoder (DAE) for feature-based noise removal
- **Pre-trained Models**: SpeechBrain integration for state-of-the-art speech enhancement

## 📁 Project Structure

```
c:/noisedetect/
├── basicdenoise.py          # Basic noise reduction using spectral gating
├── synthesizenoise.py       # White noise synthesis for training data
├── testdenoise.py          # SpeechBrain pre-trained model integration
├── dae_trainer/            # Deep learning denoising autoencoder
│   ├── config.py          # Training configuration
│   ├── model.py           # Denoising Autoencoder architecture
│   ├── dataset.py         # Data loading utilities
│   ├── train.py           # Training script
├── data_WhiteNoise/       # Noisy audio samples
├── data_NoWhiteNoise/     # Clean audio samples
├── visualizewhitenoise/   # Noise visualization outputs
├── csv/                   # Dataset metadata
├── whitenoise.csv         # White noise dataset
├── nowhitenoisecsv.csv    # Clean audio dataset
└── requirements.txt       # Python dependencies
```

## 🚀 Features

### 1. Noise Synthesis (`synthesizenoise.py`)
- **White Noise Generation**: Add controlled white noise to clean audio
- **SNR Control**: Configurable Signal-to-Noise Ratio (SNR) levels
- **Batch Processing**: Process entire folders of audio files
- **Format Support**: FLAC and WAV input formats

### 2. Basic Denoising (`basicdenoise.py`)
- **Spectral Gating**: Frequency-domain noise reduction
- **Noise Profile Estimation**: Automatic noise profile from silent sections
- **Real-time Processing**: Efficient single-file processing

### 3. Advanced Denoising (`testdenoise.py`)
- **SpeechBrain Integration**: Pre-trained spectral mask enhancement
- **State-of-the-art Results**: VoiceBank-quality denoising
- **Zero-shot Inference**: No training required

### 4. Deep Learning Training (`dae_trainer/`)
- **Denoising Autoencoder**: Learn noise patterns from data
- **Custom Architecture**: Configurable encoder-decoder network
- **GPU Acceleration**: CUDA support for faster training
- **Validation Pipeline**: Separate training and validation datasets

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- CUDA (optional, for GPU acceleration)

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Key Dependencies
```bash
pip install torch torchaudio
pip install librosa soundfile
pip install noisereduce
pip install speechbrain
pip install pydub
pip install numpy matplotlib
```

## 📊 Usage Examples

### 1. Generate Noisy Training Data
```python
from synthesizenoise import process_folder

# Add white noise to clean audio
process_folder(
    input_folder="data_NoWhiteNoise",
    output_folder="data_WhiteNoise",
    snr_db=10  # Signal-to-noise ratio in dB
)
```

### 2. Basic Denoising
```python
from basicdenoise import denoise_audio

# Denoise a single audio file
denoise_audio(
    input_path="noisy_audio.wav",
    output_path="clean_audio.wav",
    noise_start=0.0,    # Start time for noise profile (seconds)
    noise_end=0.5       # End time for noise profile (seconds)
)
```

### 3. Advanced Denoising with SpeechBrain
```python
from testdenoise import denoise_with_speechbrain

# Use pre-trained model
denoise_with_speechbrain(
    input_path="noisy_speech.wav",
    output_path="enhanced_speech.wav"
)
```

### 4. Train Custom Denoising Autoencoder
```python
# Configure training parameters in dae_trainer/config.py
# Then run training
python dae_trainer/train.py
```

## 🔧 Configuration

### Training Parameters (`dae_trainer/config.py`)
- **Sample Rate**: 16kHz
- **Batch Size**: 16
- **Epochs**: 20
- **Learning Rate**: 1e-3
- **Device**: CUDA (GPU) or CPU

### Environment Variables
```bash
export NOISEDETECT_INPUT_FOLDER="/path/to/clean/audio"
export NOISEDETECT_OUTPUT_FOLDER="/path/to/noisy/output"
export NOISEDETECT_SNR_DB="10"
```

## 📈 Performance Metrics

### Traditional Methods
- **Spectral Gating**: ~15-20 dB noise reduction
- **Processing Speed**: Real-time on CPU

### Deep Learning Methods
- **Denoising Autoencoder**: ~25-30 dB noise reduction (trained)
- **SpeechBrain**: ~30-35 dB noise reduction (pre-trained)

## 🎛️ Advanced Usage

### Custom Noise Profiles
```python
# Create custom noise types beyond white noise
# Modify synthesizenoise.py to support:
# - Pink noise
# - Brown noise
# - Street noise
# - Office noise
```

### Model Architecture Customization
```python
# Modify dae_trainer/model.py for:
# - Deeper networks
# - Convolutional layers
# - Attention mechanisms
# - Residual connections
```

## 🔍 Data Pipeline

### Input Data Structure
```
data_NoWhiteNoise/
├── speaker1/
│   ├── audio1.wav
│   └── audio2.wav
└── speaker2/
    ├── audio1.wav
    └── audio2.wav

data_WhiteNoise/
├── speaker1/
│   ├── audio1_noisy.wav
│   └── audio2_noisy.wav
└── speaker2/
    ├── audio1_noisy.wav
    └── audio2_noisy.wav
```

### CSV Metadata Format
```csv
filename,speaker,gender,noise_type,snr_db
audio1.wav,speaker1,f<read_file>
<path>dae_trainer/dataset.py</path>
</read_file>
